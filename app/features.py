from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from app.config import CONTENT_TYPES, DIFFICULTIES, SBERT_EMBEDDING_DIM
from app.embeddings import Embedder
from app.schemas import PostData


class FeatureEncoder:
    """Кодирует посты в числовые вектора для кластеризации."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        # Словари для one-hot / multi-hot
        self._content_type_vocab: dict[str, int] = {
            ct: i for i, ct in enumerate(CONTENT_TYPES)
        }
        self._difficulty_vocab: dict[str, int] = {
            str(d): i for i, d in enumerate(DIFFICULTIES)
        }
        # Динамический словарь тегов
        self._tag_vocab: dict[str, int] = {}
        self._tag_vocab_locked = False

    @property
    def tag_vocab(self) -> dict[str, int]:
        return dict(self._tag_vocab)

    def build_tag_vocab(self, all_tags: set[str]) -> None:
        """Построить словарь тегов из всех известных тегов."""
        self._tag_vocab = {tag: i for i, tag in enumerate(sorted(all_tags))}

    def _ensure_tag(self, tag: str) -> int:
        """Добавить тег в словарь если нет."""
        if tag not in self._tag_vocab:
            self._tag_vocab[tag] = len(self._tag_vocab)
        return self._tag_vocab[tag]

    def encode_post(self, post: PostData) -> np.ndarray:
        """Полный вектор поста для кластеризации.

        Структура: [sbert_384 | text_length_1 | tags_N | content_type_4 | difficulty_3]
        """
        # SBERT embedding
        text = f"{post.title} {post.body}".strip()
        sbert = self._embedder.encode(text)

        # Длина текста (log-нормализация)
        text_len = len(text)
        text_length = np.array(
            [math.log1p(text_len) / 10.0], dtype=np.float32
        )

        # Tags multi-hot
        for tag in post.tags:
            self._ensure_tag(tag)
        tags_vec = self._multi_hot(post.tags, self._tag_vocab)

        # Content type one-hot
        content_type_vec = self._one_hot(
            post.content_type, self._content_type_vocab
        )

        # Difficulty one-hot
        difficulty_vec = self._one_hot(
            str(post.difficulty), self._difficulty_vocab
        )

        return np.concatenate(
            [sbert, text_length, tags_vec, content_type_vec, difficulty_vec]
        )

    def get_feature_dim(self) -> int:
        """Текущая размерность вектора."""
        return (
            SBERT_EMBEDDING_DIM
            + 1  # text_length
            + len(self._tag_vocab)  # tags multi-hot
            + len(self._content_type_vocab)  # content_type one-hot
            + len(self._difficulty_vocab)  # difficulty one-hot
        )

    @staticmethod
    def encode_time_context(dt: datetime) -> np.ndarray:
        """Вектор временного контекста (день недели + час дня).

        Используется для ранжирования, НЕ для кластеризации.
        """
        dow = np.zeros(7, dtype=np.float32)
        dow[dt.weekday()] = 1.0

        hour = np.zeros(24, dtype=np.float32)
        hour[dt.hour] = 1.0

        return np.concatenate([dow, hour])

    @staticmethod
    def _one_hot(value: str, vocab: dict[str, int]) -> np.ndarray:
        vec = np.zeros(len(vocab), dtype=np.float32)
        if value in vocab:
            vec[vocab[value]] = 1.0
        return vec

    @staticmethod
    def _multi_hot(values: list[str], vocab: dict[str, int]) -> np.ndarray:
        vec = np.zeros(len(vocab), dtype=np.float32)
        for v in values:
            if v in vocab:
                vec[vocab[v]] = 1.0
        return vec
