from datetime import datetime
from pathlib import Path

import pytest
import pytest_asyncio

from app.schemas import ClusterData, PostData, UserInteraction, UserProfile
from app.storage import Storage


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest_asyncio.fixture
async def storage(data_dir: Path) -> Storage:
    s = Storage(data_dir)
    await s.load()
    return s


class TestUsers:
    @pytest.mark.asyncio
    async def test_upsert_and_get(self, storage: Storage) -> None:
        user = UserProfile(
            user_id="u1",
            stated_interests=["Мемы и деньги"],
            experience_level="newbie",
            registered_at=datetime(2026, 3, 15),
        )
        await storage.upsert_user(user)
        got = await storage.get_user("u1")
        assert got is not None
        assert got.user_id == "u1"
        assert got.stated_interests == ["Мемы и деньги"]

    @pytest.mark.asyncio
    async def test_get_missing(self, storage: Storage) -> None:
        assert await storage.get_user("nonexistent") is None

    @pytest.mark.asyncio
    async def test_upsert_preserves_behavior(self, storage: Storage) -> None:
        user = UserProfile(
            user_id="u1",
            stated_interests=["Мемы и деньги"],
            registered_at=datetime(2026, 3, 15),
        )
        await storage.upsert_user(user)

        interaction = UserInteraction(
            post_id="p1",
            action_type="view",
            tags=["crypto"],
            timestamp=datetime(2026, 3, 15, 12, 0),
        )
        await storage.add_interaction("u1", interaction)

        updated = UserProfile(
            user_id="u1",
            stated_interests=["Разрыв шаблона"],
            registered_at=datetime(2026, 3, 15),
        )
        await storage.upsert_user(updated)

        got = await storage.get_user("u1")
        assert got is not None
        assert got.stated_interests == ["Разрыв шаблона"]
        assert len(got.interactions) == 1
        assert got.total_views == 1

    @pytest.mark.asyncio
    async def test_add_interaction_auto_creates_user(self, storage: Storage) -> None:
        interaction = UserInteraction(
            post_id="p1",
            action_type="like",
            tags=[],
            timestamp=datetime(2026, 3, 15, 12, 0),
        )
        await storage.add_interaction("u_new", interaction)
        user = await storage.get_user("u_new")
        assert user is not None
        assert len(user.interactions) == 1

    @pytest.mark.asyncio
    async def test_view_increments_total(self, storage: Storage) -> None:
        for i in range(3):
            interaction = UserInteraction(
                post_id=f"p{i}",
                action_type="view",
                tags=[],
                timestamp=datetime(2026, 3, 15, i, 0),
            )
            await storage.add_interaction("u1", interaction)
        user = await storage.get_user("u1")
        assert user is not None
        assert user.total_views == 3

    @pytest.mark.asyncio
    async def test_interaction_limit(self, storage: Storage) -> None:
        from app.config import MAX_INTERACTIONS_PER_USER

        for i in range(MAX_INTERACTIONS_PER_USER + 10):
            await storage.add_interaction(
                "u1",
                UserInteraction(
                    post_id=f"p{i}",
                    action_type="view",
                    tags=[],
                    timestamp=datetime(2026, 3, 15, 0, 0),
                ),
            )
        user = await storage.get_user("u1")
        assert user is not None
        assert len(user.interactions) == MAX_INTERACTIONS_PER_USER

    @pytest.mark.asyncio
    async def test_update_user_data(self, storage: Storage) -> None:
        user = UserProfile(
            user_id="u1",
            registered_at=datetime(2026, 3, 15),
        )
        await storage.upsert_user(user)
        await storage.update_user_data(
            "u1",
            tag_weights={"crypto": 3.5},
            preferred_clusters=[0, 2],
            peak_hours=[20, 21],
        )
        got = await storage.get_user("u1")
        assert got is not None
        assert got.tag_weights == {"crypto": 3.5}
        assert got.preferred_clusters == [0, 2]
        assert got.peak_hours == [20, 21]


class TestPosts:
    @pytest.mark.asyncio
    async def test_upsert_and_get(self, storage: Storage) -> None:
        post = PostData(
            post_id="p1",
            title="Тест",
            body="Тело поста",
            tags=["crypto", "bitcoin"],
            content_type="prediction",
            difficulty=2,
            created_at=datetime(2026, 3, 14),
        )
        await storage.upsert_post(post)
        got = await storage.get_post("p1")
        assert got is not None
        assert got.title == "Тест"
        assert got.tags == ["crypto", "bitcoin"]

    @pytest.mark.asyncio
    async def test_get_missing(self, storage: Storage) -> None:
        assert await storage.get_post("nonexistent") is None

    @pytest.mark.asyncio
    async def test_upsert_preserves_cluster(self, storage: Storage) -> None:
        post = PostData(
            post_id="p1",
            title="Тест",
            body="Тело",
            created_at=datetime(2026, 3, 14),
        )
        await storage.upsert_post(post)
        await storage.set_post_cluster("p1", 5)

        updated = PostData(
            post_id="p1",
            title="Обновлённый",
            body="Новое тело",
            created_at=datetime(2026, 3, 14),
        )
        await storage.upsert_post(updated)

        got = await storage.get_post("p1")
        assert got is not None
        assert got.title == "Обновлённый"
        assert got.cluster_id == 5

    @pytest.mark.asyncio
    async def test_get_all_posts(self, storage: Storage) -> None:
        for i in range(5):
            await storage.upsert_post(
                PostData(
                    post_id=f"p{i}",
                    title=f"Пост {i}",
                    body="",
                    created_at=datetime(2026, 3, 14),
                )
            )
        posts = await storage.get_all_posts()
        assert len(posts) == 5

    @pytest.mark.asyncio
    async def test_increment_interactions(self, storage: Storage) -> None:
        post = PostData(
            post_id="p1",
            title="Тест",
            body="",
            created_at=datetime(2026, 3, 14),
        )
        await storage.upsert_post(post)
        await storage.increment_post_interactions("p1")
        await storage.increment_post_interactions("p1")
        got = await storage.get_post("p1")
        assert got is not None
        assert got.interaction_count == 2


class TestClusters:
    @pytest.mark.asyncio
    async def test_save_and_get(self, storage: Storage) -> None:
        data = ClusterData(
            n_clusters=3,
            cluster_tags={"0": ["crypto"], "1": ["sport"]},
            cluster_post_ids={"0": ["p1", "p2"], "1": ["p3"]},
        )
        await storage.save_clusters(data)
        got = await storage.get_clusters()
        assert got is not None
        assert got.n_clusters == 3

    @pytest.mark.asyncio
    async def test_no_clusters_initially(self, storage: Storage) -> None:
        assert await storage.get_clusters() is None


class TestPersistence:
    @pytest.mark.asyncio
    async def test_flush_and_reload(self, data_dir: Path) -> None:
        s1 = Storage(data_dir)
        await s1.load()
        await s1.upsert_user(
            UserProfile(
                user_id="u1",
                stated_interests=["Мемы и деньги"],
                registered_at=datetime(2026, 3, 15),
            )
        )
        await s1.upsert_post(
            PostData(
                post_id="p1",
                title="Тест",
                body="Тело",
                created_at=datetime(2026, 3, 14),
            )
        )
        await s1.flush()

        s2 = Storage(data_dir)
        await s2.load()
        assert await s2.get_user("u1") is not None
        assert await s2.get_post("p1") is not None

    @pytest.mark.asyncio
    async def test_no_flush_when_clean(self, data_dir: Path) -> None:
        s = Storage(data_dir)
        await s.load()
        await s.flush()
        assert not (data_dir / "users.json").exists()
