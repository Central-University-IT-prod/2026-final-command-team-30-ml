from datetime import UTC, datetime

import pytest
import pytest_asyncio

from app.explain import explain_user
from app.schemas import ClusterData, PostData, UserInteraction, UserProfile
from app.storage import Storage


@pytest_asyncio.fixture
async def storage(tmp_path):
    s = Storage(tmp_path / "data")
    await s.load()
    return s


class TestExplainWarmUser:
    """explain_user для warm-юзера с кластерами и preferred_clusters."""

    @pytest.mark.asyncio
    async def test_warm_user_with_clusters(self, storage) -> None:
        # Создаём warm-юзера (>= 5 views)
        user = UserProfile(
            user_id="u1",
            stated_interests=["Мемы и деньги"],
            content_style="memes",
            experience_level="sometimes",
            registered_at=datetime(2026, 3, 10, tzinfo=UTC),
            total_views=10,
            preferred_clusters=[0, 2],
            tag_weights={"мемы": 5.0, "crypto": 3.0, "юмор": 1.0},
            peak_hours=[20, 21, 22],
        )
        await storage.upsert_user(user)

        # Добавляем взаимодействия
        for i in range(3):
            await storage.add_interaction(
                "u1",
                UserInteraction(
                    post_id=f"p{i}",
                    action_type="like",
                    tags=["мемы"],
                    timestamp=datetime(2026, 3, 14, 20, i, tzinfo=UTC),
                ),
            )

        # Сохраняем кластеры
        clusters = ClusterData(
            computed_at=datetime(2026, 3, 14, tzinfo=UTC),
            n_clusters=3,
            cluster_tags={
                "0": ["мемы", "юмор", "шитпост"],
                "1": ["политика", "выборы"],
                "2": ["crypto", "bitcoin", "defi"],
            },
            cluster_post_ids={
                "0": ["p0", "p1"],
                "1": ["p2", "p3"],
                "2": ["p4", "p5"],
            },
        )
        await storage.save_clusters(clusters)

        result = await explain_user("u1", storage)

        assert result["status"] == "personalized"
        assert result["total_views"] == 10
        assert result["preferred_clusters"] == [0, 2]
        # cluster_descriptions должны быть заполнены для preferred кластеров
        assert "0" in result["cluster_descriptions"]
        assert "2" in result["cluster_descriptions"]
        assert result["cluster_descriptions"]["0"] == ["мемы", "юмор", "шитпост"]
        assert result["cluster_descriptions"]["2"] == ["crypto", "bitcoin", "defi"]
        # Кластер 1 не в preferred — не должен быть
        assert "1" not in result["cluster_descriptions"]
        assert len(result["recent_actions"]) == 3
        assert result["content_style"] == "memes"
