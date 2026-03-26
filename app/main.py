from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

import app.config as config
from app.clustering import PostClusterer
from app.config import ACTION_WEIGHTS
from app.embeddings import MockEmbedder, SBertEmbedder
from app.explain import explain_user
from app.features import FeatureEncoder
from app.recommender import Recommender
from app.schemas import (
    ExplainResponse,
    FeedbackRequest,
    PostData,
    RecommendRequest,
    RecommendResponse,
    RegisterPostRequest,
    StatusResponse,
    UserInteraction,
    UserProfile,
    UserProfileRequest,
)
from app.storage import Storage

logger = logging.getLogger(__name__)

# Флаг для тестов: использовать MockEmbedder
USE_MOCK_EMBEDDER = False


async def _periodic_flush(storage: Storage) -> None:
    """Фоновый таск: сброс данных на диск."""
    from app.config import FLUSH_INTERVAL_SECONDS

    while True:
        await asyncio.sleep(FLUSH_INTERVAL_SECONDS)
        try:
            await storage.flush()
        except Exception as e:
            logger.error("Ошибка flush: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    storage = Storage(config.DATA_DIR)
    await storage.load()

    # Embedder
    if USE_MOCK_EMBEDDER:
        embedder = MockEmbedder()
    else:
        embedder = SBertEmbedder()
        embedder.load()

    encoder = FeatureEncoder(embedder)
    clusterer = PostClusterer(storage, encoder)
    recommender = Recommender(storage)

    app.state.storage = storage
    app.state.embedder = embedder
    app.state.encoder = encoder
    app.state.clusterer = clusterer
    app.state.recommender = recommender

    # Рекластеризация при старте
    await clusterer.recompute_if_stale()

    flush_task = asyncio.create_task(_periodic_flush(storage))

    yield

    # Shutdown
    flush_task.cancel()
    try:
        await flush_task
    except asyncio.CancelledError:
        pass
    await storage.flush()


# --- Теги для группировки эндпоинтов ---
TAGS_METADATA = [
    {
        "name": "Контент",
        "description": "Регистрация постов и профилей пользователей в ML-системе",
    },
    {
        "name": "Рекомендации",
        "description": "Персонализированная лента и feedback-loop",
    },
    {
        "name": "Служебные",
        "description": "Health check и отладка",
    },
]

app = FastAPI(
    title="Sparkday ML",
    description=(
        "ML-сервис персонализации ленты Sparkday. "
        "Thompson Sampling + SBERT-эмбеддинги + HDBSCAN-кластеризация. "
        "Принимает посты, профили и feedback, возвращает персонализированные рекомендации."
    ),
    version="1.0.0",
    openapi_tags=TAGS_METADATA,
    servers=[
        {"url": "https://ml.sparkday.win", "description": "Production"},
        {"url": "http://158.160.18.178:8081", "description": "Dev"},
        {"url": "http://158.160.18.178:8082", "description": "Prod (прямой доступ)"},
    ],
    root_path_in_servers=False,
    lifespan=lifespan,
)


# --- Эндпоинты ---


@app.get(
    "/",
    tags=["Служебные"],
    summary="Health check",
    description="Проверка доступности сервиса. Возвращает `{\"status\": \"ok\"}` если сервер работает.",
    operation_id="getHealth",
)
async def health() -> StatusResponse:
    return StatusResponse()


@app.post(
    "/posts",
    tags=["Контент"],
    summary="Регистрация поста",
    description=(
        "Регистрирует новый пост в ML-системе. "
        "В фоне строит SBERT-эмбеддинг текста и при необходимости перекластеризует все посты. "
        "Вызывать при создании поста в основном API."
    ),
    operation_id="registerPost",
    status_code=201,
    responses={
        201: {"description": "Пост зарегистрирован"},
    },
)
async def register_post(
    req: RegisterPostRequest, request: Request, bg: BackgroundTasks
) -> StatusResponse:
    storage: Storage = request.app.state.storage
    clusterer: PostClusterer = request.app.state.clusterer

    post = PostData(
        post_id=req.post_id,
        title=req.title,
        body=req.body,
        tags=req.tags,
        content_type=req.content_type,
        difficulty=req.difficulty,
        created_at=req.created_at,
    )
    await storage.upsert_post(post)

    # В фоне: эмбеддинг + рекластеризация если надо
    bg.add_task(clusterer.encode_and_cache, post)
    bg.add_task(clusterer.recompute_if_stale)

    return StatusResponse()


@app.delete(
    "/posts/{post_id}",
    tags=["Контент"],
    summary="Удаление поста",
    description=(
        "Удаляет пост из ML-системы. После удаления пост не будет рекомендоваться. "
        "Вызывать при удалении поста в основном API."
    ),
    operation_id="deletePost",
    responses={
        200: {"description": "Пост удалён"},
        404: {"description": "Пост не найден в ML-системе"},
    },
)
async def delete_post(post_id: str, request: Request) -> StatusResponse:
    storage: Storage = request.app.state.storage
    deleted = await storage.delete_post(post_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Пост не найден")
    return StatusResponse()


@app.post(
    "/users/profile",
    tags=["Контент"],
    summary="Регистрация профиля",
    description=(
        "Регистрирует или обновляет профиль пользователя после прохождения опросника (3 экрана). "
        "При обновлении поведенческие данные сохраняются — перезаписываются только анкетные поля."
    ),
    operation_id="registerUser",
    status_code=201,
    responses={
        201: {"description": "Профиль зарегистрирован / обновлён"},
    },
)
async def register_user(
    req: UserProfileRequest, request: Request
) -> StatusResponse:
    storage: Storage = request.app.state.storage
    user = UserProfile(
        user_id=req.user_id,
        stated_interests=req.stated_interests,
        experience_level=req.experience_level,
        content_style=req.content_style,
        registered_at=req.registered_at,
    )
    await storage.upsert_user(user)
    return StatusResponse()


@app.post(
    "/feedback",
    tags=["Рекомендации"],
    summary="Feedback",
    description=(
        "Фиксирует действие пользователя над постом (view, like, bet и т.д.). "
        "Главный источник данных для персонализации. "
        "Отправлять fire-and-forget (timeout 200ms, ошибки игнорировать)."
    ),
    operation_id="sendFeedback",
)
async def feedback(
    req: FeedbackRequest,
    request: Request,
    bg: BackgroundTasks,
) -> StatusResponse:
    storage: Storage = request.app.state.storage
    recommender: Recommender = request.app.state.recommender

    interaction = UserInteraction(
        post_id=req.post_id,
        action_type=req.action_type,
        tags=req.tags,
        timestamp=datetime.now(UTC),
        metadata=req.metadata,
    )
    await storage.add_interaction(req.user_id, interaction)
    await storage.increment_post_interactions(req.post_id)

    # Обновление tag_weights, peak_hours и preferred_clusters в фоне
    bg.add_task(_update_user_model, storage, req.user_id)
    bg.add_task(recommender.update_user_clusters, req.user_id)

    return StatusResponse()


@app.post(
    "/recommend",
    tags=["Рекомендации"],
    summary="Рекомендации",
    description=(
        "Возвращает до 25 рекомендованных постов, отсортированных по релевантности. "
        "Стратегия зависит от истории пользователя: популярные → cold start → персонализация."
    ),
    operation_id="getRecommendations",
)
async def recommend(
    req: RecommendRequest, request: Request
) -> RecommendResponse:
    recommender: Recommender = request.app.state.recommender
    results = await recommender.recommend(req.user_id)
    return RecommendResponse(
        post_ids=[pid for pid, _ in results],
        scores=[round(score, 4) for _, score in results],
    )


@app.get(
    "/explain/{user_id}",
    tags=["Служебные"],
    summary="Explain",
    description=(
        "Показывает стратегию рекомендаций для пользователя. "
        "Для демо и отладки — не использовать в продакшн-клиенте."
    ),
    operation_id="explainUser",
)
async def explain(user_id: str, request: Request) -> ExplainResponse:
    storage: Storage = request.app.state.storage
    data = await explain_user(user_id, storage)
    return ExplainResponse(**data)


async def _update_user_model(storage: Storage, user_id: str) -> None:
    """Пересчёт tag_weights и peak_hours пользователя."""
    user = await storage.get_user(user_id)
    if user is None:
        return

    tag_weights: dict[str, float] = {}
    for interaction in user.interactions:
        weight = ACTION_WEIGHTS.get(interaction.action_type, 1.0)
        for tag in interaction.tags:
            tag_weights[tag] = tag_weights.get(tag, 0.0) + weight

    hour_counts: dict[int, int] = {}
    for interaction in user.interactions:
        if interaction.action_type == "view":
            h = interaction.timestamp.hour
            hour_counts[h] = hour_counts.get(h, 0) + 1

    peak_hours: list[int] = []
    if hour_counts:
        sorted_hours = sorted(
            hour_counts.items(), key=lambda x: x[1], reverse=True
        )
        peak_hours = [h for h, _ in sorted_hours[:3]]

    await storage.update_user_data(
        user_id,
        tag_weights=tag_weights,
        peak_hours=peak_hours,
    )
