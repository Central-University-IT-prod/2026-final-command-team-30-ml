from __future__ import annotations

from typing import Any

from app.recommender import compute_alpha
from app.schemas import ClusterData
from app.storage import Storage


async def explain_user(user_id: str, storage: Storage) -> dict[str, Any]:
    """Возвращает объяснение рекомендательной стратегии для пользователя."""
    user = await storage.get_user(user_id)
    if user is None:
        return {
            "user_id": user_id,
            "status": "unknown",
            "strategy": "global_popular",
            "description": "Пользователь не найден, показываем популярные посты",
        }

    is_cold = user.total_views < 5
    alpha = compute_alpha(user.total_views)
    clusters: ClusterData | None = await storage.get_clusters()

    top_tags = dict(
        sorted(
            user.tag_weights.items(), key=lambda x: x[1], reverse=True
        )[:10]
    )

    cluster_descriptions: dict[str, list[str]] = {}
    if clusters:
        for cid in user.preferred_clusters:
            cid_str = str(cid)
            if cid_str in clusters.cluster_tags:
                cluster_descriptions[cid_str] = clusters.cluster_tags[cid_str]

    recent_actions = [
        {
            "post_id": i.post_id,
            "action": i.action_type,
            "timestamp": i.timestamp.isoformat(),
        }
        for i in user.interactions[-5:]
    ]

    return {
        "user_id": user_id,
        "status": "cold_start" if is_cold else "personalized",
        "registered_at": user.registered_at.isoformat(),
        "total_views": user.total_views,
        "total_interactions": len(user.interactions),
        "alpha": round(alpha, 3),
        "alpha_meaning": f"interests={round(1 - alpha, 2)}, behavior={round(alpha, 2)}",
        "experience_level": user.experience_level,
        "content_style": user.content_style,
        "stated_interests": user.stated_interests,
        "top_tags": top_tags,
        "preferred_clusters": user.preferred_clusters,
        "cluster_descriptions": cluster_descriptions,
        "peak_activity_hours": user.peak_hours,
        "strategy": (
            "stated_interests + popular"
            if is_cold
            else "cluster_affinity + tag_match + freshness + time_context"
        ),
        "recent_actions": recent_actions,
    }
