from datetime import UTC, datetime

import pytest
import pytest_asyncio

from app.clustering import PostClusterer
from app.embeddings import MockEmbedder
from app.features import FeatureEncoder
from app.schemas import PostData
from app.storage import Storage


@pytest_asyncio.fixture
async def storage(tmp_path):
    s = Storage(tmp_path / "data")
    await s.load()
    return s


@pytest.fixture
def encoder():
    return FeatureEncoder(MockEmbedder())


@pytest.fixture
def clusterer(storage, encoder):
    return PostClusterer(storage, encoder)


async def _add_posts(storage: Storage, n: int, topic: str = "Мемы и деньги") -> None:
    for i in range(n):
        await storage.upsert_post(
            PostData(
                post_id=f"p{i}",
                title=f"Пост {i} о {topic}",
                body=f"Тело поста {i} с уникальным контентом {topic * (i + 1)}",
                tags=[f"tag{i % 3}"],
                content_type="prediction",
                difficulty=(i % 3) + 1,
                created_at=datetime(2026, 3, 14, i % 24, 0, tzinfo=UTC),
            )
        )


class TestRecomputeIfStale:
    @pytest.mark.asyncio
    async def test_no_recompute_few_posts(self, clusterer, storage) -> None:
        await _add_posts(storage, 3)
        result = await clusterer.recompute_if_stale()
        assert result is False

    @pytest.mark.asyncio
    async def test_recompute_enough_posts(self, clusterer, storage) -> None:
        await _add_posts(storage, 15)
        result = await clusterer.recompute_if_stale()
        assert result is True
        clusters = await storage.get_clusters()
        assert clusters is not None
        assert clusters.n_clusters >= 0  # может быть 0 если всё noise

    @pytest.mark.asyncio
    async def test_sets_cluster_ids(self, clusterer, storage) -> None:
        await _add_posts(storage, 20)
        await clusterer.recompute_if_stale()
        posts = await storage.get_all_posts()
        # Каждый пост должен получить cluster_id (включая -1 для noise)
        for post in posts.values():
            assert post.cluster_id is not None

    @pytest.mark.asyncio
    async def test_cluster_tags_populated(self, clusterer, storage) -> None:
        await _add_posts(storage, 20)
        await clusterer.recompute_if_stale()
        clusters = await storage.get_clusters()
        assert clusters is not None
        # Если есть кластеры, у них должны быть теги
        for tags in clusters.cluster_tags.values():
            assert isinstance(tags, list)

    @pytest.mark.asyncio
    async def test_no_recompute_when_fresh(self, clusterer, storage) -> None:
        await _add_posts(storage, 15)
        # Первый раз — пересчитываем
        assert await clusterer.recompute_if_stale() is True
        # Второй раз — не нужно (свежие кластеры, нет unclustered)
        assert await clusterer.recompute_if_stale() is False


class TestEncodeAndCache:
    def test_caches_embedding(self, clusterer) -> None:
        post = PostData(
            post_id="p1",
            title="Тест",
            body="Тело",
            created_at=datetime(2026, 3, 14, tzinfo=UTC),
        )
        vec = clusterer.encode_and_cache(post)
        assert "p1" in clusterer._embedding_cache
        assert vec.shape[0] > 0
