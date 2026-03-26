import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient с временной директорией для данных и MockEmbedder."""
    import app.config as config
    import app.main as main

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(main, "USE_MOCK_EMBEDDER", True)
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_health(self, client: TestClient) -> None:
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestPosts:
    def test_register_post(self, client: TestClient) -> None:
        resp = client.post(
            "/posts",
            json={
                "post_id": "p1",
                "title": "BTC к 100к?",
                "body": "Анализ движения биткоина",
                "tags": ["crypto", "bitcoin", "рост"],
                "content_type": "prediction",
                "difficulty": 2,
            },
        )
        assert resp.status_code == 201
        assert resp.json() == {"status": "ok"}

    def test_register_post_minimal(self, client: TestClient) -> None:
        resp = client.post(
            "/posts",
            json={"post_id": "p2", "title": "Тест", "body": "Тело"},
        )
        assert resp.status_code == 201

    def test_register_post_missing_fields(self, client: TestClient) -> None:
        resp = client.post("/posts", json={"post_id": "p3"})
        assert resp.status_code == 422


class TestDeletePost:
    def test_delete_existing_post(self, client: TestClient) -> None:
        client.post(
            "/posts",
            json={"post_id": "p1", "title": "Тест", "body": "Тело"},
        )
        resp = client.delete("/posts/p1")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    def test_delete_nonexistent_post(self, client: TestClient) -> None:
        resp = client.delete("/posts/nonexistent")
        assert resp.status_code == 404

    def test_deleted_post_not_recommended(self, client: TestClient) -> None:
        for i in range(3):
            client.post(
                "/posts",
                json={"post_id": f"p{i}", "title": f"Пост {i}", "body": "Тело"},
            )
        client.delete("/posts/p0")
        resp = client.post("/recommend", json={"user_id": "unknown"})
        post_ids = resp.json()["post_ids"]
        assert "p0" not in post_ids

    def test_delete_idempotent(self, client: TestClient) -> None:
        client.post(
            "/posts",
            json={"post_id": "p1", "title": "Тест", "body": "Тело"},
        )
        assert client.delete("/posts/p1").status_code == 200
        assert client.delete("/posts/p1").status_code == 404


class TestUsers:
    def test_register_user(self, client: TestClient) -> None:
        resp = client.post(
            "/users/profile",
            json={
                "user_id": "u1",
                "stated_interests": ["Мемы и деньги", "Разрыв шаблона"],
                "experience_level": "sometimes",
                "content_style": "memes",
            },
        )
        assert resp.status_code == 201
        assert resp.json() == {"status": "ok"}

    def test_register_user_minimal(self, client: TestClient) -> None:
        resp = client.post(
            "/users/profile",
            json={"user_id": "u2"},
        )
        assert resp.status_code == 201


class TestFeedback:
    def test_feedback_view(self, client: TestClient) -> None:
        resp = client.post(
            "/feedback",
            json={
                "user_id": "u1",
                "post_id": "p1",
                "action_type": "view",
                "tags": ["crypto"],
                "metadata": {"view_seconds": 12},
            },
        )
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    def test_feedback_like(self, client: TestClient) -> None:
        resp = client.post(
            "/feedback",
            json={
                "user_id": "u1",
                "post_id": "p1",
                "action_type": "like",
                "tags": ["crypto"],
            },
        )
        assert resp.status_code == 200

    def test_feedback_bet(self, client: TestClient) -> None:
        resp = client.post(
            "/feedback",
            json={
                "user_id": "u1",
                "post_id": "p1",
                "action_type": "bet",
                "tags": [],
                "metadata": {"choice": "option_a", "amount": 100},
            },
        )
        assert resp.status_code == 200

    def test_feedback_creates_user(self, client: TestClient) -> None:
        client.post(
            "/feedback",
            json={
                "user_id": "u_new",
                "post_id": "p1",
                "action_type": "view",
                "tags": [],
            },
        )
        resp = client.get("/explain/u_new")
        assert resp.status_code == 200
        assert resp.json()["status"] == "cold_start"


class TestRecommend:
    def test_recommend_empty(self, client: TestClient) -> None:
        resp = client.post("/recommend", json={"user_id": "u1"})
        assert resp.status_code == 200
        assert "post_ids" in resp.json()

    def test_recommend_returns_posts(self, client: TestClient) -> None:
        for i in range(5):
            client.post(
                "/posts",
                json={"post_id": f"p{i}", "title": f"Пост {i}", "body": "Тело"},
            )
        # Неизвестный юзер — получает популярные
        resp = client.post("/recommend", json={"user_id": "unknown"})
        data = resp.json()
        assert len(data["post_ids"]) == 5
        assert len(data["scores"]) == 5
        assert all(0.0 <= s <= 1.0 for s in data["scores"])

    def test_recommend_known_user(self, client: TestClient) -> None:
        for i in range(5):
            client.post(
                "/posts",
                json={
                    "post_id": f"p{i}",
                    "title": f"Пост {i}",
                    "body": "Тело",
                    "tags": ["мемы", "юмор"],
                },
            )
        client.post(
            "/users/profile",
            json={
                "user_id": "u1",
                "stated_interests": ["Мемы и деньги"],
            },
        )
        resp = client.post("/recommend", json={"user_id": "u1"})
        data = resp.json()
        assert len(data["post_ids"]) > 0
        assert len(data["scores"]) == len(data["post_ids"])
        assert all(0.0 <= s <= 1.0 for s in data["scores"])


class TestValidation:
    """Невалидные enum-значения должны давать 422."""

    def test_invalid_action_type(self, client: TestClient) -> None:
        resp = client.post(
            "/feedback",
            json={"user_id": "u1", "post_id": "p1", "action_type": "invalid"},
        )
        assert resp.status_code == 422

    def test_invalid_content_type(self, client: TestClient) -> None:
        resp = client.post(
            "/posts",
            json={
                "post_id": "p1",
                "title": "Тест",
                "body": "Тело",
                "content_type": "invalid",
            },
        )
        assert resp.status_code == 422

    def test_invalid_experience_level(self, client: TestClient) -> None:
        resp = client.post(
            "/users/profile",
            json={"user_id": "u1", "experience_level": "invalid"},
        )
        assert resp.status_code == 422

    def test_invalid_content_style(self, client: TestClient) -> None:
        resp = client.post(
            "/users/profile",
            json={"user_id": "u1", "content_style": "invalid"},
        )
        assert resp.status_code == 422

    def test_difficulty_out_of_range(self, client: TestClient) -> None:
        resp = client.post(
            "/posts",
            json={
                "post_id": "p1",
                "title": "Тест",
                "body": "Тело",
                "difficulty": 5,
            },
        )
        assert resp.status_code == 422

    def test_empty_post_id(self, client: TestClient) -> None:
        resp = client.post(
            "/posts",
            json={"post_id": "", "title": "Тест", "body": "Тело"},
        )
        assert resp.status_code == 422

    def test_empty_user_id(self, client: TestClient) -> None:
        resp = client.post("/recommend", json={"user_id": ""})
        assert resp.status_code == 422


class TestExplain:
    def test_explain_unknown(self, client: TestClient) -> None:
        resp = client.get("/explain/unknown_user")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "unknown"
        assert data["strategy"] == "global_popular"

    def test_explain_cold_start(self, client: TestClient) -> None:
        client.post(
            "/users/profile",
            json={
                "user_id": "u1",
                "stated_interests": ["Мемы и деньги"],
            },
        )
        resp = client.get("/explain/u1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "cold_start"
        assert "Мемы и деньги" in data["stated_interests"]
