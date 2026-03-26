from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


# === Перечисления ===


class ActionType(StrEnum):
    view = "view"
    skip = "skip"
    like = "like"
    comment = "comment"
    share = "share"
    bet = "bet"


class ContentType(StrEnum):
    prediction = "prediction"
    news = "news"
    quiz = "quiz"
    other = "other"


class ExperienceLevel(StrEnum):
    newbie = "newbie"
    sometimes = "sometimes"
    trader = "trader"


class ContentStyle(StrEnum):
    facts = "facts"
    memes = "memes"
    all = "all"


class UserStatus(StrEnum):
    unknown = "unknown"
    cold_start = "cold_start"
    personalized = "personalized"


# === Запросы ===


class RegisterPostRequest(BaseModel):
    """Регистрация нового поста в ML-системе."""

    model_config = {"json_schema_extra": {
        "examples": [{
            "post_id": "123",
            "title": "Биткоин пробьёт $100k до конца года?",
            "body": "Аналитики Goldman Sachs прогнозируют рост BTC на фоне снижения ставки ФРС.",
            "tags": ["crypto", "bitcoin", "прогноз"],
            "content_type": "prediction",
            "difficulty": 2,
        }],
    }}

    post_id: str = Field(
        ...,
        description="Уникальный ID поста из основного API",
        min_length=1,
        examples=["123", "456"],
    )
    title: str = Field(
        ...,
        description="Заголовок поста",
        min_length=1,
        examples=["Биткоин пробьёт $100k до конца года?"],
    )
    body: str = Field(
        ...,
        description="Текст поста — используется для построения эмбеддинга",
        examples=["Аналитики Goldman Sachs прогнозируют рост BTC..."],
    )
    tags: list[str] = Field(
        default=[],
        description="Теги поста (1-5 штук), определяются бэкендом при создании",
        examples=[["crypto", "bitcoin", "прогноз"]],
    )
    content_type: ContentType = Field(
        default=ContentType.other,
        description="Тип контента поста",
    )
    difficulty: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Сложность поста: 1 (лёгкий), 2 (средний), 3 (сложный)",
        examples=[1, 2, 3],
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Дата создания поста (ISO 8601 UTC)",
    )


class UserProfileRequest(BaseModel):
    """Регистрация или обновление профиля пользователя после прохождения опросника."""

    model_config = {"json_schema_extra": {
        "examples": [{
            "user_id": "42",
            "stated_interests": ["Разрыв шаблона", "Грязные деньги", "Взлёт и падение"],
            "experience_level": "trader",
            "content_style": "memes",
        }],
    }}

    user_id: str = Field(
        ...,
        description="Уникальный ID пользователя из основного API",
        min_length=1,
        examples=["42", "100"],
    )
    stated_interests: list[str] = Field(
        default=[],
        description="Экран 1 опросника: выбранные интересы (минимум 3)",
        examples=[["Разрыв шаблона", "Грязные деньги", "Взлёт и падение"]],
    )
    experience_level: ExperienceLevel = Field(
        default=ExperienceLevel.newbie,
        description="Экран 2: уровень опыта пользователя с финансами",
    )
    content_style: ContentStyle = Field(
        default=ContentStyle.all,
        description="Экран 3: предпочитаемый стиль контента",
    )
    registered_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Дата регистрации пользователя (ISO 8601 UTC)",
    )


class FeedbackRequest(BaseModel):
    """Действие пользователя над постом. Главный источник данных для персонализации."""

    model_config = {"json_schema_extra": {
        "examples": [{
            "user_id": "42",
            "post_id": "123",
            "action_type": "view",
            "tags": ["crypto", "bitcoin"],
            "metadata": {"view_seconds": 15},
        }],
    }}

    user_id: str = Field(
        ...,
        description="ID пользователя, совершившего действие",
        min_length=1,
        examples=["42"],
    )
    post_id: str = Field(
        ...,
        description="ID поста, над которым совершено действие",
        min_length=1,
        examples=["123"],
    )
    action_type: ActionType = Field(
        ...,
        description="Тип действия пользователя",
    )
    tags: list[str] = Field(
        default=[],
        description="Теги поста (бэкенд прикладывает автоматически)",
        examples=[["crypto", "bitcoin"]],
    )
    metadata: dict[str, Any] = Field(
        default={},
        description="Дополнительные данные: view_seconds для view/skip, choice+amount для bet",
        examples=[{"view_seconds": 15}],
    )


class RecommendRequest(BaseModel):
    """Запрос персонализированных рекомендаций для ленты."""

    model_config = {"json_schema_extra": {
        "examples": [{"user_id": "42"}],
    }}

    user_id: str = Field(
        ...,
        description="ID пользователя, для которого запрашиваются рекомендации",
        min_length=1,
        examples=["42"],
    )


# === Ответы ===


class StatusResponse(BaseModel):
    """Стандартный ответ об успешной операции."""

    status: str = Field(
        default="ok",
        description="Статус операции",
        examples=["ok"],
    )


class RecommendResponse(BaseModel):
    """Список рекомендованных постов, отсортированных по релевантности."""

    model_config = {"json_schema_extra": {
        "examples": [{
            "post_ids": ["42", "17", "3", "91"],
            "scores": [0.95, 0.87, 0.74, 0.61],
        }],
    }}

    post_ids: list[str] = Field(
        ...,
        description="ID рекомендованных постов (до 25), отсортированные по убыванию score",
        examples=[["42", "17", "3", "91"]],
    )
    scores: list[float] = Field(
        ...,
        description="Score релевантности [0.0, 1.0] для каждого поста, в том же порядке",
        examples=[[0.95, 0.87, 0.74, 0.61]],
    )


class ExplainResponse(BaseModel):
    """Объяснение рекомендательной стратегии для пользователя (дебаг)."""

    model_config = {"json_schema_extra": {
        "examples": [{
            "user_id": "42",
            "status": "cold_start",
            "total_views": 2,
            "total_interactions": 3,
            "alpha": 0.3,
            "alpha_meaning": "interests=0.7, behavior=0.3",
            "stated_interests": ["Разрыв шаблона", "Грязные деньги"],
            "experience_level": "trader",
            "content_style": "memes",
            "top_tags": {"crypto": 4.0, "bitcoin": 3.0},
            "preferred_clusters": [],
            "cluster_descriptions": {},
            "peak_activity_hours": [],
            "strategy": "stated_interests + popular",
            "recent_actions": [
                {"post_id": "123", "action": "view", "timestamp": "2026-03-15T12:00:00+00:00"},
            ],
        }],
    }}

    user_id: str = Field(..., description="ID пользователя")
    status: UserStatus = Field(..., description="Стадия: unknown / cold_start / personalized")
    registered_at: str | None = Field(
        default=None,
        description="Дата регистрации (ISO 8601), None если пользователь не найден",
    )
    total_views: int = Field(default=0, description="Общее количество просмотров")
    total_interactions: int = Field(default=0, description="Общее количество взаимодействий")
    alpha: float = Field(
        default=0.0,
        description="Вес поведения: 0 = только интересы, 1 = только поведение",
    )
    alpha_meaning: str = Field(
        default="",
        description="Расшифровка alpha: доля интересов и поведения",
    )
    experience_level: str = Field(default="", description="Уровень опыта")
    content_style: str = Field(default="", description="Предпочитаемый стиль контента")
    stated_interests: list[str] = Field(default=[], description="Заявленные интересы из опросника")
    top_tags: dict[str, float] = Field(
        default={},
        description="Топ-10 тегов по весу из реального поведения",
    )
    preferred_clusters: list[int] = Field(
        default=[],
        description="ID кластеров, которые пользователь смотрит чаще всего",
    )
    cluster_descriptions: dict[str, list[str]] = Field(
        default={},
        description="Топ-теги для каждого предпочитаемого кластера",
    )
    peak_activity_hours: list[int] = Field(
        default=[],
        description="3 часа наибольшей активности пользователя",
    )
    strategy: str = Field(
        ...,
        description="Применяемая стратегия рекомендаций",
    )
    description: str | None = Field(
        default=None,
        description="Текстовое пояснение (для unknown-пользователей)",
    )
    recent_actions: list[dict[str, Any]] = Field(
        default=[],
        description="Последние 5 действий: post_id, action, timestamp",
    )


# === Внутренние модели (хранение) ===


class UserInteraction(BaseModel):
    post_id: str
    action_type: str
    tags: list[str] = []
    timestamp: datetime
    metadata: dict[str, Any] = {}


class UserProfile(BaseModel):
    user_id: str
    stated_interests: list[str] = []
    experience_level: str = "newbie"
    content_style: str = "all"
    registered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Поведенческие данные (DB2)
    interactions: list[UserInteraction] = []
    total_views: int = 0
    tag_weights: dict[str, float] = {}
    preferred_clusters: list[int] = []
    peak_hours: list[int] = []


class PostData(BaseModel):
    post_id: str
    title: str
    body: str
    tags: list[str] = []
    content_type: str = "other"
    difficulty: int = 2
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cluster_id: int | None = None
    interaction_count: int = 0  # глобальный счётчик взаимодействий


class ClusterData(BaseModel):
    computed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    n_clusters: int = 0
    cluster_tags: dict[str, list[str]] = {}  # cluster_id -> top tags
    cluster_post_ids: dict[str, list[str]] = {}  # cluster_id -> post_ids
