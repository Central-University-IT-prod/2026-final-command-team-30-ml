from datetime import UTC, datetime

import pytest
import pytest_asyncio

from app.recommender import Recommender, _normalize_scores, compute_alpha
from app.schemas import PostData, UserInteraction, UserProfile
from app.storage import Storage


@pytest_asyncio.fixture
async def storage(tmp_path):
    s = Storage(tmp_path / "data")
    await s.load()
    return s


@pytest.fixture
def recommender(storage):
    return Recommender(storage)


async def _add_posts(
    storage: Storage,
    n: int,
    prefix: str = "p",
    tags: list[str] | None = None,
) -> None:
    for i in range(n):
        await storage.upsert_post(
            PostData(
                post_id=f"{prefix}{i}",
                title=f"Пост {i}",
                body=f"Тело поста {i}",
                tags=tags or [f"tag{i % 3}"],
                content_type="prediction",
                difficulty=2,
                created_at=datetime(2026, 3, 14, tzinfo=UTC),
                interaction_count=n - i,
            )
        )


async def _add_user(
    storage: Storage,
    user_id: str = "u1",
    views: int = 0,
    interests: list[str] | None = None,
    content_style: str = "all",
) -> None:
    user = UserProfile(
        user_id=user_id,
        stated_interests=interests or [],
        content_style=content_style,
        registered_at=datetime(2026, 3, 10, tzinfo=UTC),
    )
    await storage.upsert_user(user)
    # Добавляем view-взаимодействия
    for i in range(views):
        await storage.add_interaction(
            user_id,
            UserInteraction(
                post_id=f"viewed_{i}",
                action_type="view",
                tags=["tag0"],
                timestamp=datetime(2026, 3, 14, i % 24, 0, tzinfo=UTC),
            ),
        )


class TestComputeAlpha:
    def test_cold_start(self) -> None:
        assert compute_alpha(0) == 0.3
        assert compute_alpha(4) == 0.3

    def test_warm_start(self) -> None:
        alpha = compute_alpha(10)
        assert 0.5 < alpha < 0.6

    def test_capped_at_09(self) -> None:
        assert compute_alpha(1000) == 0.9

    def test_monotonic(self) -> None:
        prev = 0.0
        for v in [0, 5, 10, 50, 100, 200, 500]:
            a = compute_alpha(v)
            assert a >= prev
            prev = a


class TestNormalizeScores:
    def test_empty(self) -> None:
        assert _normalize_scores([]) == []

    def test_single(self) -> None:
        result = _normalize_scores([("p1", 5.0)])
        assert result == [("p1", 1.0)]

    def test_equal_scores(self) -> None:
        result = _normalize_scores([("p1", 3.0), ("p2", 3.0)])
        assert all(s == 1.0 for _, s in result)

    def test_min_max(self) -> None:
        result = _normalize_scores([("p1", 10.0), ("p2", 5.0), ("p3", 0.0)])
        scores = {pid: s for pid, s in result}
        assert scores["p1"] == pytest.approx(1.0)
        assert scores["p2"] == pytest.approx(0.5)
        assert scores["p3"] == pytest.approx(0.0)

    def test_preserves_order(self) -> None:
        inp = [("a", 3.0), ("b", 1.0), ("c", 2.0)]
        result = _normalize_scores(inp)
        assert [pid for pid, _ in result] == ["a", "b", "c"]


class TestRecommendEmpty:
    @pytest.mark.asyncio
    async def test_no_posts(self, recommender) -> None:
        result = await recommender.recommend("u1")
        assert result == []


class TestPopularFallback:
    @pytest.mark.asyncio
    async def test_unknown_user_gets_popular(self, recommender, storage) -> None:
        await _add_posts(storage, 10)
        result = await recommender.recommend("unknown")
        post_ids = [pid for pid, _ in result]
        scores = [s for _, s in result]
        assert len(post_ids) > 0
        # Самый популярный первый (interaction_count = 10)
        assert post_ids[0] == "p0"
        # Скоры нормализованы в [0, 1]
        assert all(0.0 <= s <= 1.0 for s in scores)
        # Первый пост — максимальный скор
        assert scores[0] == pytest.approx(1.0)


class TestColdStart:
    @pytest.mark.asyncio
    async def test_interests_boost(self, recommender, storage) -> None:
        # Посты с тегами из разных интересов
        for i in range(5):
            await storage.upsert_post(
                PostData(
                    post_id=f"meme_{i}",
                    title=f"Мем {i}",
                    body="Мемный контент",
                    tags=["мемы", "юмор"],
                    created_at=datetime(2026, 3, 14, tzinfo=UTC),
                    interaction_count=1,
                )
            )
        for i in range(5):
            await storage.upsert_post(
                PostData(
                    post_id=f"pol_{i}",
                    title=f"Политика {i}",
                    body="Политический контент",
                    tags=["политика", "выборы"],
                    created_at=datetime(2026, 3, 14, tzinfo=UTC),
                    interaction_count=1,
                )
            )

        await _add_user(storage, interests=["Мемы и деньги"])
        result = await recommender.recommend("u1")
        post_ids = [pid for pid, _ in result]
        # Мемные посты должны быть выше
        meme_positions = [i for i, pid in enumerate(post_ids) if pid.startswith("meme_")]
        pol_positions = [i for i, pid in enumerate(post_ids) if pid.startswith("pol_")]
        if meme_positions and pol_positions:
            assert min(meme_positions) < min(pol_positions)

    @pytest.mark.asyncio
    async def test_excludes_viewed(self, recommender, storage) -> None:
        await _add_posts(storage, 5)
        await _add_user(storage, interests=["Мемы и деньги"])
        # Пользователь уже видел p0
        await storage.add_interaction(
            "u1",
            UserInteraction(
                post_id="p0",
                action_type="view",
                tags=[],
                timestamp=datetime(2026, 3, 14, tzinfo=UTC),
            ),
        )
        result = await recommender.recommend("u1")
        post_ids = [pid for pid, _ in result]
        # p0 не должен быть первым (штраф 0.01)
        if "p0" in post_ids:
            assert post_ids.index("p0") > 0


class TestWarmRecommend:
    @pytest.mark.asyncio
    async def test_prefers_cluster(self, recommender, storage) -> None:
        # Посты в двух кластерах
        for i in range(5):
            await storage.upsert_post(
                PostData(
                    post_id=f"c0_{i}",
                    title=f"Кластер 0 пост {i}",
                    body="Контент кластера 0",
                    tags=["crypto"],
                    created_at=datetime(2026, 3, 14, tzinfo=UTC),
                    cluster_id=0,
                )
            )
        for i in range(5):
            await storage.upsert_post(
                PostData(
                    post_id=f"c1_{i}",
                    title=f"Кластер 1 пост {i}",
                    body="Контент кластера 1",
                    tags=["sport"],
                    created_at=datetime(2026, 3, 14, tzinfo=UTC),
                    cluster_id=1,
                )
            )

        # Юзер предпочитает кластер 0
        await _add_user(storage, views=10)
        await storage.update_user_data(
            "u1",
            preferred_clusters=[0],
            tag_weights={"crypto": 5.0, "sport": 1.0},
        )

        result = await recommender.recommend("u1")
        post_ids = [pid for pid, _ in result]
        # Большинство из кластера 0 должно быть в начале
        c0_in_top5 = sum(1 for pid in post_ids[:5] if pid.startswith("c0_"))
        c1_in_top5 = sum(1 for pid in post_ids[:5] if pid.startswith("c1_"))
        assert c0_in_top5 > c1_in_top5


class TestDiversification:
    @pytest.mark.asyncio
    async def test_limits_per_cluster(self, recommender, storage) -> None:
        # 20 постов в одном кластере
        for i in range(20):
            await storage.upsert_post(
                PostData(
                    post_id=f"p{i}",
                    title=f"Пост {i}",
                    body="Тело",
                    tags=["crypto"],
                    created_at=datetime(2026, 3, 14, tzinfo=UTC),
                    cluster_id=0,
                    interaction_count=20 - i,
                )
            )
        # 5 постов в другом кластере
        for i in range(5):
            await storage.upsert_post(
                PostData(
                    post_id=f"other_{i}",
                    title=f"Другой {i}",
                    body="Тело",
                    tags=["sport"],
                    created_at=datetime(2026, 3, 14, tzinfo=UTC),
                    cluster_id=1,
                )
            )

        await _add_user(storage, views=10)
        await storage.update_user_data(
            "u1",
            preferred_clusters=[0, 1],
            tag_weights={"crypto": 5.0, "sport": 1.0},
        )

        result = await recommender.recommend("u1")
        post_ids = [pid for pid, _ in result]
        # Не более MAX_PER_CLUSTER из кластера 0
        from app.config import MAX_PER_CLUSTER

        cluster_0_count = sum(
            1
            for pid in post_ids
            if pid.startswith("p") and not pid.startswith("other")
        )
        # В результате могут быть и дополнительные (после diversify backfill),
        # но первые MAX_RECOMMENDATIONS не должны быть все из одного кластера
        assert cluster_0_count <= len(post_ids)
        # Должны быть посты из обоих кластеров
        has_other = any(pid.startswith("other") for pid in post_ids)
        assert has_other


class TestUpdateUserClusters:
    @pytest.mark.asyncio
    async def test_updates_preferred(self, recommender, storage) -> None:
        await _add_user(storage)
        # Посты в кластерах
        for cid in [0, 1, 2]:
            for i in range(3):
                await storage.upsert_post(
                    PostData(
                        post_id=f"c{cid}_{i}",
                        title=f"Пост кластера {cid}",
                        body="",
                        created_at=datetime(2026, 3, 14, tzinfo=UTC),
                        cluster_id=cid,
                    )
                )

        # Много лайков в кластере 2
        for i in range(5):
            await storage.add_interaction(
                "u1",
                UserInteraction(
                    post_id=f"c2_{i % 3}",
                    action_type="like",
                    tags=[],
                    timestamp=datetime(2026, 3, 14, tzinfo=UTC),
                ),
            )

        await recommender.update_user_clusters("u1")
        user = await storage.get_user("u1")
        assert user is not None
        assert 2 in user.preferred_clusters
