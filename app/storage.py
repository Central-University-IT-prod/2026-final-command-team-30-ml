from __future__ import annotations

import asyncio
import json
import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import MAX_INTERACTIONS_PER_USER
from app.schemas import ClusterData, PostData, UserInteraction, UserProfile

logger = logging.getLogger(__name__)


class Storage:
    """Потокобезопасное JSON-хранилище: in-memory + периодический flush на диск."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._users: dict[str, UserProfile] = {}
        self._posts: dict[str, PostData] = {}
        self._clusters: ClusterData | None = None
        self._lock = asyncio.Lock()
        self._dirty = False

    # --- Загрузка / сохранение ---

    async def load(self) -> None:
        """Загрузить данные с диска при старте."""
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._users = await self._load_file("users.json", self._parse_users)
        self._posts = await self._load_file("posts.json", self._parse_posts)
        self._clusters = await self._load_file(
            "clusters.json", self._parse_clusters
        )
        logger.info(
            "Storage загружен: %d юзеров, %d постов",
            len(self._users),
            len(self._posts),
        )

    async def flush(self) -> None:
        """Сбросить данные на диск (atomic write)."""
        async with self._lock:
            if not self._dirty:
                return
            await self._save_file(
                "users.json",
                {uid: u.model_dump(mode="json") for uid, u in self._users.items()},
            )
            await self._save_file(
                "posts.json",
                {pid: p.model_dump(mode="json") for pid, p in self._posts.items()},
            )
            if self._clusters is not None:
                await self._save_file(
                    "clusters.json", self._clusters.model_dump(mode="json")
                )
            self._dirty = False
            logger.debug("Storage сброшен на диск")

    # --- Users ---

    async def get_user(self, user_id: str) -> UserProfile | None:
        async with self._lock:
            return self._users.get(user_id)

    async def upsert_user(self, profile: UserProfile) -> None:
        async with self._lock:
            existing = self._users.get(profile.user_id)
            if existing is not None:
                # Сохраняем поведенческие данные при обновлении профиля
                profile.interactions = existing.interactions
                profile.total_views = existing.total_views
                profile.tag_weights = existing.tag_weights
                profile.preferred_clusters = existing.preferred_clusters
                profile.peak_hours = existing.peak_hours
            self._users[profile.user_id] = profile
            self._dirty = True

    async def add_interaction(
        self, user_id: str, interaction: UserInteraction
    ) -> None:
        async with self._lock:
            user = self._users.get(user_id)
            if user is None:
                # Автоматическое создание профиля при первом feedback
                user = UserProfile(
                    user_id=user_id,
                    registered_at=interaction.timestamp,
                )
                self._users[user_id] = user

            user.interactions.append(interaction)
            # Ограничиваем количество хранимых взаимодействий
            if len(user.interactions) > MAX_INTERACTIONS_PER_USER:
                user.interactions = user.interactions[-MAX_INTERACTIONS_PER_USER:]

            if interaction.action_type == "view":
                user.total_views += 1

            self._dirty = True

    async def get_all_users(self) -> dict[str, UserProfile]:
        async with self._lock:
            return dict(self._users)

    async def update_user_data(
        self,
        user_id: str,
        *,
        tag_weights: dict[str, float] | None = None,
        preferred_clusters: list[int] | None = None,
        peak_hours: list[int] | None = None,
    ) -> None:
        """Обновить вычисляемые поля пользователя."""
        async with self._lock:
            user = self._users.get(user_id)
            if user is None:
                return
            if tag_weights is not None:
                user.tag_weights = tag_weights
            if preferred_clusters is not None:
                user.preferred_clusters = preferred_clusters
            if peak_hours is not None:
                user.peak_hours = peak_hours
            self._dirty = True

    # --- Posts ---

    async def get_post(self, post_id: str) -> PostData | None:
        async with self._lock:
            return self._posts.get(post_id)

    async def upsert_post(self, post: PostData) -> None:
        async with self._lock:
            existing = self._posts.get(post.post_id)
            if existing is not None:
                post.cluster_id = existing.cluster_id
                post.interaction_count = existing.interaction_count
            self._posts[post.post_id] = post
            self._dirty = True

    async def delete_post(self, post_id: str) -> bool:
        """Удалить пост. Возвращает True если пост существовал."""
        async with self._lock:
            if post_id not in self._posts:
                return False
            del self._posts[post_id]
            self._dirty = True
            return True

    async def get_all_posts(self) -> dict[str, PostData]:
        async with self._lock:
            return dict(self._posts)

    async def increment_post_interactions(self, post_id: str) -> None:
        async with self._lock:
            post = self._posts.get(post_id)
            if post is not None:
                post.interaction_count += 1
                self._dirty = True

    async def set_post_cluster(self, post_id: str, cluster_id: int) -> None:
        async with self._lock:
            post = self._posts.get(post_id)
            if post is not None:
                post.cluster_id = cluster_id
                self._dirty = True

    # --- Clusters ---

    async def get_clusters(self) -> ClusterData | None:
        async with self._lock:
            return self._clusters

    async def save_clusters(self, data: ClusterData) -> None:
        async with self._lock:
            self._clusters = data
            self._dirty = True

    # --- Приватные методы ---

    async def _load_file(
        self, filename: str, parser: Any
    ) -> Any:
        path = self._data_dir / filename
        if not path.exists():
            return parser(None)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return parser(raw)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("Ошибка чтения %s: %s", filename, e)
            return parser(None)

    async def _save_file(self, filename: str, data: Any) -> None:
        path = self._data_dir / filename
        self._data_dir.mkdir(parents=True, exist_ok=True)
        # Atomic write через tmp-файл
        fd, tmp_path = tempfile.mkstemp(
            dir=self._data_dir, suffix=".tmp"
        )
        try:
            import os

            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, default=str)
            Path(tmp_path).replace(path)
        except Exception:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    @staticmethod
    def _parse_users(raw: Any) -> dict[str, UserProfile]:
        if raw is None:
            return {}
        result: dict[str, UserProfile] = {}
        for uid, data in raw.items():
            try:
                result[uid] = UserProfile.model_validate(data)
            except Exception as e:
                logger.warning("Ошибка парсинга юзера %s: %s", uid, e)
        return result

    @staticmethod
    def _parse_posts(raw: Any) -> dict[str, PostData]:
        if raw is None:
            return {}
        result: dict[str, PostData] = {}
        for pid, data in raw.items():
            try:
                result[pid] = PostData.model_validate(data)
            except Exception as e:
                logger.warning("Ошибка парсинга поста %s: %s", pid, e)
        return result

    @staticmethod
    def _parse_clusters(raw: Any) -> ClusterData | None:
        if raw is None:
            return None
        try:
            return ClusterData.model_validate(raw)
        except Exception as e:
            logger.warning("Ошибка парсинга кластеров: %s", e)
            return None
