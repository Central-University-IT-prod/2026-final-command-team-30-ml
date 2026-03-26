from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from app.config import SBERT_EMBEDDING_DIM, SBERT_MODEL_NAME

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Интерфейс для embed-моделей (позволяет мокать в тестах)."""

    def encode(self, text: str) -> np.ndarray: ...


class SBertEmbedder:
    """SBERT embedder на базе sentence-transformers."""

    def __init__(self, model_name: str = SBERT_MODEL_NAME) -> None:
        self._model_name = model_name
        self._model = None

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer

        logger.info("Загрузка SBERT модели: %s", self._model_name)
        self._model = SentenceTransformer(self._model_name)
        logger.info("SBERT модель загружена")

    def encode(self, text: str) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Модель не загружена, вызовите load()")
        embedding = self._model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32)


class MockEmbedder:
    """Мок-embedder для тестов: возвращает детерминированный вектор."""

    def __init__(self, dim: int = SBERT_EMBEDDING_DIM, seed: int = 42) -> None:
        self._dim = dim
        self._rng = np.random.default_rng(seed)

    def encode(self, text: str) -> np.ndarray:
        # Детерминированный вектор на основе хэша текста
        text_seed = hash(text) % (2**31)
        rng = np.random.default_rng(text_seed)
        vec = rng.standard_normal(self._dim).astype(np.float32)
        # L2-нормализация
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec
