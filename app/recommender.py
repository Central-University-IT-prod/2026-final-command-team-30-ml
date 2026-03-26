from __future__ import annotations

import math
from collections import defaultdict
from datetime import UTC, datetime

import random

from app.config import (
    ACTION_WEIGHTS,
    COLD_START_THRESHOLD,
    ENTERTAINMENT_TAGS,
    EXPLORATION_RATIO,
    FACTUAL_TAGS,
    FRESHNESS_HALF_LIFE_HOURS,
    INTEREST_TAG_MAP,
    MAX_CANDIDATES,
    MAX_PER_CLUSTER,
    MAX_RECOMMENDATIONS,
    NEIGHBOR_INTERESTS,
)
from app.schemas import PostData, UserProfile
from app.storage import Storage


def compute_alpha(total_views: int) -> float:
    """Динамический коэффициент: чем больше просмотров, тем больше вес поведения."""
    if total_views < COLD_START_THRESHOLD:
        return 0.3
    return min(0.9, 0.5 + total_views / 200)


def _normalize_scores(
    scored: list[tuple[str, float]],
) -> list[tuple[str, float]]:
    """Min-max нормализация скоров в [0.0, 1.0]."""
    if not scored:
        return []
    values = [s for _, s in scored]
    min_s = min(values)
    max_s = max(values)
    if max_s <= min_s:
        return [(pid, 1.0) for pid, _ in scored]
    spread = max_s - min_s
    return [(pid, (s - min_s) / spread) for pid, s in scored]


class Recommender:
    """Рекомендательный движок."""

    def __init__(self, storage: Storage) -> None:
        self._storage = storage

    async def recommend(self, user_id: str) -> list[tuple[str, float]]:
        """Главный метод: возвращает список (post_id, score) с нормализованным score в [0, 1]."""
        user = await self._storage.get_user(user_id)
        posts = await self._storage.get_all_posts()

        if not posts:
            return []

        if user is None:
            raw = self._popular_posts(posts)
        elif user.total_views < COLD_START_THRESHOLD:
            raw = self._cold_start(user, posts)
        else:
            raw = self._warm_recommend(user, posts)

        return _normalize_scores(raw)

    def _popular_posts(self, posts: dict[str, PostData]) -> list[tuple[str, float]]:
        """Fallback: топ по взаимодействиям."""
        sorted_posts = sorted(
            posts.values(),
            key=lambda p: p.interaction_count,
            reverse=True,
        )
        return [
            (p.post_id, math.log1p(p.interaction_count))
            for p in sorted_posts[:MAX_RECOMMENDATIONS]
        ]

    def _cold_start(
        self, user: UserProfile, posts: dict[str, PostData]
    ) -> list[tuple[str, float]]:
        """Cold start: stated_interests + соседние интересы + популярные + exploration."""
        alpha = compute_alpha(user.total_views)
        now = datetime.now(UTC)
        viewed_ids = {i.post_id for i in user.interactions}

        # Собираем теги: прямые интересы (вес 1.0) + соседние (вес 0.3)
        interest_tags: dict[str, float] = {}
        for interest in user.stated_interests:
            for tag in INTEREST_TAG_MAP.get(interest, []):
                interest_tags[tag] = max(interest_tags.get(tag, 0.0), 1.0)
            # Соседние интересы — пониженный вес
            for neighbor in NEIGHBOR_INTERESTS.get(interest, []):
                for tag in INTEREST_TAG_MAP.get(neighbor, []):
                    if tag not in interest_tags:
                        interest_tags[tag] = 0.3

        scored: list[tuple[str, float]] = []
        for post in posts.values():
            if post.post_id in viewed_ids:
                continue

            # Совпадение с интересами (прямые + соседние с весами)
            post_tags_set = set(post.tags)
            interest_score = sum(
                interest_tags.get(tag, 0.0) for tag in post_tags_set
            )

            # Популярность (floor 0.1 чтобы пост без совпадений не был = 0)
            popularity = math.log1p(post.interaction_count) + 0.1

            # Совместимость стиля
            style_bonus = self._style_bonus(user, post)

            # Свежесть
            freshness = self._freshness(post, now)

            # Временной контекст
            time_bonus = self._time_relevance(post, now)

            score = (
                (1 - alpha) * interest_score
                + alpha * popularity
            ) * freshness * time_bonus * style_bonus

            scored.append((post.post_id, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        # Exploration: 80% по скору + 20% из оставшихся (популярные из других тем)
        return self._mix_exploration(scored)

    def _warm_recommend(
        self, user: UserProfile, posts: dict[str, PostData]
    ) -> list[tuple[str, float]]:
        """Warm user: кластерная афинность + теги + свежесть + время + exploration."""
        alpha = compute_alpha(user.total_views)
        now = datetime.now(UTC)
        viewed_ids = {i.post_id for i in user.interactions}
        preferred = set(user.preferred_clusters)
        is_peak = now.hour in user.peak_hours

        scored: list[tuple[str, float, int | None]] = []
        for post in posts.values():
            # Штраф за уже просмотренные
            engagement_inverse = 0.01 if post.post_id in viewed_ids else 1.0

            # Кластерная афинность
            cluster_affinity = self._cluster_affinity(post, preferred)

            # Tag match
            tag_match = 0.0
            for tag in post.tags:
                tag_match += user.tag_weights.get(tag, 0.0)
            # Нормализация
            max_tag = max(user.tag_weights.values()) if user.tag_weights else 1.0
            tag_match = tag_match / max(max_tag, 1.0)

            # Популярность (небольшой вклад чтобы новые популярные посты не тонули)
            popularity = math.log1p(post.interaction_count) * 0.1

            # Свежесть
            freshness = self._freshness(post, now)

            # Время
            time_bonus = self._time_relevance(post, now)

            # View time strategy: peak → exploration (0.8), off-peak → exploitation (1.2)
            view_time_factor = 0.8 if is_peak else 1.2

            # Стиль
            style_bonus = self._style_bonus(user, post)

            score = (
                alpha * cluster_affinity
                + (1 - alpha) * tag_match
                + popularity
            ) * freshness * time_bonus * engagement_inverse * view_time_factor * style_bonus

            scored.append((post.post_id, score, post.cluster_id))

        scored.sort(key=lambda x: x[1], reverse=True)

        # Diversification + exploration
        diversified = self._diversify(scored)

        # Exploration: заменяем последние 20% на случайные из других кластеров
        n_explore = max(1, int(len(diversified) * EXPLORATION_RATIO))
        n_exploit = len(diversified) - n_explore
        exploit_part = diversified[:n_exploit]
        exploit_ids = {pid for pid, _ in exploit_part}

        # Кандидаты для exploration: не в exploit, не просмотренные, приоритет свежим
        explore_pool = [
            (pid, s) for pid, s, _ in scored
            if pid not in exploit_ids and pid not in viewed_ids
        ]
        if explore_pool:
            weights = [max(s, 0.01) for _, s in explore_pool]
            k = min(n_explore, len(explore_pool))
            chosen = set()
            pool = list(range(len(explore_pool)))
            pool_w = list(weights)
            for _ in range(k):
                if not pool:
                    break
                idx = random.choices(pool, weights=pool_w, k=1)[0]
                pos = pool.index(idx)
                chosen.add(idx)
                pool.pop(pos)
                pool_w.pop(pos)
            explore = [explore_pool[i] for i in sorted(chosen)]
        else:
            explore = diversified[n_exploit:]

        return exploit_part + explore

    @staticmethod
    def _mix_exploration(
        scored: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        """Берём 80% по скору + 20% exploration из остатка (популярные/разные)."""
        n_exploit = max(1, int(MAX_RECOMMENDATIONS * (1 - EXPLORATION_RATIO)))
        n_explore = MAX_RECOMMENDATIONS - n_exploit

        # Exploitation: топ по скору
        exploit = scored[:n_exploit]

        # Exploration: из оставшихся берём случайные (с весом на скор)
        remaining = scored[n_exploit:]
        if remaining and n_explore > 0:
            # Взвешенный выбор: скор + небольшой рандом
            weights = [max(s, 0.01) for _, s in remaining]
            k = min(n_explore, len(remaining))
            explore_indices = set()
            # weighted sample без replacement
            pool = list(range(len(remaining)))
            pool_weights = list(weights)
            for _ in range(k):
                if not pool:
                    break
                chosen = random.choices(pool, weights=pool_weights, k=1)[0]
                idx_in_pool = pool.index(chosen)
                explore_indices.add(chosen)
                pool.pop(idx_in_pool)
                pool_weights.pop(idx_in_pool)
            explore = [remaining[i] for i in sorted(explore_indices)]
        else:
            explore = []

        return exploit + explore

    @staticmethod
    def _cluster_affinity(post: PostData, preferred: set[int]) -> float:
        if post.cluster_id is None:
            return 0.2
        if post.cluster_id == -1:
            return 0.05
        if post.cluster_id in preferred:
            return 1.0
        return 0.3

    @staticmethod
    def _freshness(post: PostData, now: datetime) -> float:
        """Exponential decay: half-life = FRESHNESS_HALF_LIFE_HOURS."""
        try:
            age_hours = (now - post.created_at).total_seconds() / 3600
        except TypeError:
            # naive vs aware datetime
            age_hours = (
                now.replace(tzinfo=None) - post.created_at.replace(tzinfo=None)
            ).total_seconds() / 3600
        if age_hours < 0:
            age_hours = 0
        decay = math.exp(-0.693 * age_hours / FRESHNESS_HALF_LIFE_HOURS)
        return max(decay, 0.01)

    @staticmethod
    def _time_relevance(post: PostData, now: datetime) -> float:
        """Буст/штраф по текущему дню и часу."""
        is_weekend = now.weekday() >= 5
        is_evening = 18 <= now.hour <= 23
        is_morning = 6 <= now.hour <= 9

        post_tags_set = set(post.tags)
        is_entertainment = bool(post_tags_set & ENTERTAINMENT_TAGS)

        bonus = 1.0
        if (is_weekend or is_evening) and is_entertainment:
            bonus *= 1.3
        if is_morning and not is_entertainment:
            bonus *= 1.2
        if is_morning and is_entertainment:
            bonus *= 0.8
        return bonus

    @staticmethod
    def _style_bonus(user: UserProfile, post: PostData) -> float:
        """Буст по стилю контента пользователя."""
        style = user.content_style
        if style == "all":
            return 1.0

        post_tags_set = set(post.tags)
        is_meme = bool(post_tags_set & ENTERTAINMENT_TAGS)
        is_factual = bool(post_tags_set & FACTUAL_TAGS)

        if style == "memes" and is_meme:
            return 1.3
        if style == "facts" and is_factual:
            return 1.3
        return 0.8

    @staticmethod
    def _diversify(
        scored: list[tuple[str, float, int | None]],
    ) -> list[tuple[str, float]]:
        """Из top candidates берём до MAX_RECOMMENDATIONS, ограничивая по кластерам."""
        candidates = scored[:MAX_CANDIDATES]
        result: list[tuple[str, float]] = []
        cluster_counts: dict[int | None, int] = defaultdict(int)

        for pid, score, cluster_id in candidates:
            if len(result) >= MAX_RECOMMENDATIONS:
                break
            if cluster_id is not None and cluster_id != -1:
                if cluster_counts[cluster_id] >= MAX_PER_CLUSTER:
                    continue
                cluster_counts[cluster_id] += 1
            result.append((pid, score))

        # Если не набрали MAX_RECOMMENDATIONS — добавляем оставшихся
        if len(result) < MAX_RECOMMENDATIONS:
            added = {pid for pid, _ in result}
            for pid, score, _cluster in candidates:
                if pid not in added:
                    result.append((pid, score))
                    if len(result) >= MAX_RECOMMENDATIONS:
                        break

        return result

    async def update_user_clusters(self, user_id: str) -> None:
        """Пересчитать preferred_clusters пользователя на основе истории."""
        user = await self._storage.get_user(user_id)
        if user is None:
            return

        cluster_scores: dict[int, float] = defaultdict(float)
        for interaction in user.interactions[-100:]:
            post = await self._storage.get_post(interaction.post_id)
            if post and post.cluster_id is not None and post.cluster_id != -1:
                weight = ACTION_WEIGHTS.get(interaction.action_type, 1.0)
                cluster_scores[post.cluster_id] += weight

        if not cluster_scores:
            return

        sorted_clusters = sorted(
            cluster_scores.items(), key=lambda x: x[1], reverse=True
        )
        preferred = [cid for cid, _ in sorted_clusters[:3]]

        await self._storage.update_user_data(
            user_id, preferred_clusters=preferred
        )
