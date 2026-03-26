from datetime import datetime

import numpy as np

from app.config import CONTENT_TYPES, SBERT_EMBEDDING_DIM
from app.embeddings import MockEmbedder
from app.features import FeatureEncoder
from app.schemas import PostData


def _make_encoder() -> FeatureEncoder:
    return FeatureEncoder(MockEmbedder())


def _make_post(**kwargs) -> PostData:
    defaults = {
        "post_id": "p1",
        "title": "Тестовый заголовок",
        "body": "Тело поста",
        "tags": ["crypto"],
        "content_type": "prediction",
        "difficulty": 2,
        "created_at": datetime(2026, 3, 14),
    }
    defaults.update(kwargs)
    return PostData(**defaults)


class TestEncodePost:
    def test_returns_numpy_array(self) -> None:
        encoder = _make_encoder()
        vec = encoder.encode_post(_make_post())
        assert isinstance(vec, np.ndarray)
        assert vec.dtype == np.float32

    def test_consistent_encoding(self) -> None:
        encoder = _make_encoder()
        post = _make_post()
        v1 = encoder.encode_post(post)
        v2 = encoder.encode_post(post)
        np.testing.assert_array_equal(v1, v2)

    def test_different_posts_different_vectors(self) -> None:
        encoder = _make_encoder()
        v1 = encoder.encode_post(_make_post(title="Пост 1"))
        v2 = encoder.encode_post(_make_post(title="Пост 2"))
        assert not np.allclose(v1[:SBERT_EMBEDDING_DIM], v2[:SBERT_EMBEDDING_DIM])

    def test_has_sbert_embedding(self) -> None:
        encoder = _make_encoder()
        vec = encoder.encode_post(_make_post())
        sbert_part = vec[:SBERT_EMBEDDING_DIM]
        assert sbert_part.shape == (SBERT_EMBEDDING_DIM,)
        # Не нулевой вектор
        assert np.linalg.norm(sbert_part) > 0

    def test_text_length_feature(self) -> None:
        encoder = _make_encoder()
        short = encoder.encode_post(_make_post(title="A", body="B"))
        long = encoder.encode_post(_make_post(title="A" * 100, body="B" * 100))
        # text_length — элемент после SBERT
        assert long[SBERT_EMBEDDING_DIM] > short[SBERT_EMBEDDING_DIM]

    def test_tags_multi_hot(self) -> None:
        encoder = _make_encoder()
        encoder.build_tag_vocab({"crypto", "sport", "memes"})
        vec = encoder.encode_post(
            _make_post(tags=["crypto", "sport"])
        )
        tag_start = SBERT_EMBEDDING_DIM + 1
        tag_count = len(encoder.tag_vocab)
        tag_slice = vec[tag_start : tag_start + tag_count]
        # 2 из 3 тегов активны
        assert np.sum(tag_slice) == 2.0

    def test_dynamic_tag_vocab(self) -> None:
        encoder = _make_encoder()
        encoder.encode_post(_make_post(tags=["new_tag1"]))
        encoder.encode_post(_make_post(tags=["new_tag1", "new_tag2"]))
        assert "new_tag1" in encoder.tag_vocab
        assert "new_tag2" in encoder.tag_vocab

    def test_content_type_one_hot(self) -> None:
        encoder = _make_encoder()
        vec = encoder.encode_post(_make_post(content_type="prediction"))
        ct_idx = CONTENT_TYPES.index("prediction")
        tag_count = len(encoder.tag_vocab)
        ct_start = SBERT_EMBEDDING_DIM + 1 + tag_count
        assert vec[ct_start + ct_idx] == 1.0

    def test_feature_dim(self) -> None:
        encoder = _make_encoder()
        encoder.build_tag_vocab({"a", "b", "c"})
        dim = encoder.get_feature_dim()
        vec = encoder.encode_post(_make_post(tags=["a"]))
        assert vec.shape[0] == dim


class TestTimeContext:
    def test_weekday(self) -> None:
        # 2026-03-16 — понедельник (weekday=0)
        vec = FeatureEncoder.encode_time_context(datetime(2026, 3, 16, 10, 0))
        assert vec[0] == 1.0  # понедельник
        assert np.sum(vec[:7]) == 1.0

    def test_weekend(self) -> None:
        # 2026-03-15 — воскресенье (weekday=6)
        vec = FeatureEncoder.encode_time_context(datetime(2026, 3, 15, 10, 0))
        assert vec[6] == 1.0

    def test_hour(self) -> None:
        vec = FeatureEncoder.encode_time_context(datetime(2026, 3, 15, 20, 0))
        assert vec[7 + 20] == 1.0  # offset 7 (дни) + час 20
        assert np.sum(vec[7:]) == 1.0

    def test_shape(self) -> None:
        vec = FeatureEncoder.encode_time_context(datetime(2026, 3, 15, 12, 0))
        assert vec.shape == (31,)  # 7 + 24
