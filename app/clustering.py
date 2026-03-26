from __future__ import annotations

import logging
from collections import Counter
from datetime import UTC, datetime

import hdbscan
import numpy as np
from sklearn.preprocessing import normalize

from app.config import (
    HDBSCAN_MIN_CLUSTER_SIZE,
    MIN_POSTS_FOR_CLUSTERING,
    RECOMPUTE_THRESHOLD,
    STALENESS_HOURS,
)
from app.features import FeatureEncoder
from app.schemas import ClusterData, PostData
from app.storage import Storage

logger = logging.getLogger(__name__)


class PostClusterer:
    """Кластеризация постов через HDBSCAN."""

    def __init__(self, storage: Storage, encoder: FeatureEncoder) -> None:
        self._storage = storage
        self._encoder = encoder
        # Кэш эмбеддингов {post_id: vector}
        self._embedding_cache: dict[str, np.ndarray] = {}

    def encode_and_cache(self, post: PostData) -> np.ndarray:
        """Вычислить и закэшировать вектор поста."""
        vec = self._encoder.encode_post(post)
        self._embedding_cache[post.post_id] = vec
        return vec

    async def recompute_if_stale(self) -> bool:
        """Проверяет, нужен ли пересчёт, и запускает."""
        posts = await self._storage.get_all_posts()

        if len(posts) < MIN_POSTS_FOR_CLUSTERING:
            return False

        clusters = await self._storage.get_clusters()

        if clusters is None:
            await self._recompute(posts)
            return True

        unclustered = sum(1 for p in posts.values() if p.cluster_id is None)
        age_hours = (
            datetime.now(UTC) - clusters.computed_at
        ).total_seconds() / 3600

        if unclustered >= RECOMPUTE_THRESHOLD or age_hours > STALENESS_HOURS:
            await self._recompute(posts)
            return True

        return False

    async def _recompute(self, posts: dict[str, PostData]) -> None:
        """Запускает HDBSCAN кластеризацию."""
        logger.info("Рекластеризация: %d постов", len(posts))

        # Собираем все теги для консистентного vocab
        all_tags: set[str] = set()
        for post in posts.values():
            all_tags.update(post.tags)
        self._encoder.build_tag_vocab(all_tags)

        # Вычисляем / берём из кэша вектора
        vectors: list[np.ndarray] = []
        post_ids: list[str] = []

        for pid, post in posts.items():
            if pid in self._embedding_cache:
                vec = self._embedding_cache[pid]
                # Если размерность изменилась (новые теги), пересчитываем
                expected_dim = self._encoder.get_feature_dim()
                if vec.shape[0] != expected_dim:
                    vec = self.encode_and_cache(post)
            else:
                vec = self.encode_and_cache(post)
            vectors.append(vec)
            post_ids.append(pid)

        X = np.array(vectors)
        # L2-нормализация
        X_normalized = normalize(X, norm="l2")

        # HDBSCAN
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min(HDBSCAN_MIN_CLUSTER_SIZE, max(2, len(posts) // 3)),
            metric="euclidean",
            core_dist_n_jobs=1,
        )
        labels = clusterer.fit_predict(X_normalized)

        # Обновляем cluster_id в постах
        for pid, label in zip(post_ids, labels):
            await self._storage.set_post_cluster(pid, int(label))

        # Собираем метаданные кластеров
        cluster_data = self._build_cluster_data(labels, post_ids, posts)
        await self._storage.save_clusters(cluster_data)

        logger.info(
            "Кластеризация завершена: %d кластеров, %d noise",
            cluster_data.n_clusters,
            sum(1 for l in labels if l == -1),
        )

    @staticmethod
    def _build_cluster_data(
        labels: np.ndarray,
        post_ids: list[str],
        posts: dict[str, PostData],
    ) -> ClusterData:
        """Собирает метаданные кластеров."""
        cluster_post_ids: dict[str, list[str]] = {}
        cluster_tags: dict[str, list[str]] = {}

        unique_labels = set(int(l) for l in labels if l != -1)

        for label in unique_labels:
            label_str = str(label)
            pids = [
                post_ids[i]
                for i, l in enumerate(labels)
                if int(l) == label
            ]
            cluster_post_ids[label_str] = pids

            # Топ-5 тегов кластера
            tag_counter: Counter[str] = Counter()
            for pid in pids:
                if pid in posts:
                    tag_counter.update(posts[pid].tags)
            top_tags = [tag for tag, _ in tag_counter.most_common(5)]
            cluster_tags[label_str] = top_tags

        return ClusterData(
            computed_at=datetime.now(UTC),
            n_clusters=len(unique_labels),
            cluster_tags=cluster_tags,
            cluster_post_ids=cluster_post_ids,
        )
