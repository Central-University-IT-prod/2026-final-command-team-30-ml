# Sparkday ML

ML-сервис персонализации ленты для соцсети Sparkday.
SBERT-эмбеддинги + HDBSCAN-кластеризация + адаптивное ранжирование с exploration/exploitation.

## Как работает

```
Новый пост ──► POST /posts ──► SBERT-эмбеддинг + кластеризация (фон)

Регистрация ──► POST /users/profile (3 экрана опросника)

Действие ──► POST /feedback ──► обновление модели пользователя (фон)
                                  ├── tag_weights
                                  ├── peak_hours
                                  └── preferred_clusters

Лента ──► POST /recommend
            ├── неизвестный юзер → популярные посты
            ├── < 5 просмотров  → интересы из опросника + популярность
            └── >= 5 просмотров → кластеры + теги + время + свежесть
```

Дополнительные факторы ранжирования:
- **Свежесть** — exponential decay, полураспад 24ч
- **Время суток** — вечером/выходные буст мемам, утром — серьёзному контенту
- **Стиль** — буст по предпочтению пользователя (facts / memes / all)
- **Диверсификация** — макс 5 постов из одного кластера
- **Exploration** — 20% ленты — случайные посты из других тем

## Быстрый старт

### Локально

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8081 --reload
```

Сервер будет доступен на `http://localhost:8081`. Интерактивная документация — `/docs`.

### Docker

```bash
docker build -t sparkday-ml .
docker run -p 8081:8081 -v ./data:/app/data sparkday-ml
```

## Тесты

```bash
pip install pytest pytest-asyncio httpx
python -m pytest tests/ -v
```

87 тестов: API-эндпоинты, storage, рекомендательный движок, кластеризация, feature encoding.

## API

| Метод | Эндпоинт | Описание |
|-------|----------|----------|
| `GET` | `/` | Health check |
| `POST` | `/posts` | Регистрация поста |
| `DELETE` | `/posts/{post_id}` | Удаление поста |
| `POST` | `/users/profile` | Регистрация/обновление профиля |
| `POST` | `/feedback` | Действие пользователя (view, like, bet...) |
| `POST` | `/recommend` | Персонализированные рекомендации (до 25 постов) |
| `GET` | `/explain/{user_id}` | Дебаг: стратегия рекомендаций для юзера |

Полное описание API с примерами — [API.md](API.md).

## Стек

- **Python 3.12** + **FastAPI** + **Pydantic v2**
- **sentence-transformers** (`paraphrase-multilingual-MiniLM-L12-v2`) — мультиязычные эмбеддинги
- **HDBSCAN** — кластеризация постов
- **scikit-learn** — нормализация признаков
- **JSON-файл** — хранилище (atomic write, периодический flush)

## Структура проекта

```
app/
├── main.py          # FastAPI-приложение, эндпоинты, lifespan
├── config.py        # Константы, маппинг интересов → теги
├── schemas.py       # Pydantic-модели запросов/ответов/хранения
├── storage.py       # In-memory хранилище + JSON persistence
├── recommender.py   # Ранжирование: cold start, warm, popular
├── clustering.py    # HDBSCAN-кластеризация постов
├── embeddings.py    # SBERT embedder + mock для тестов
├── features.py      # Feature encoder (SBERT + tags + metadata)
└── explain.py       # /explain эндпоинт: объяснение стратегии
tests/
├── test_main.py     # Интеграционные тесты API
├── test_storage.py  # Юнит-тесты хранилища
├── test_recommend.py# Тесты рекомендательного движка
├── test_clustering.py# Тесты кластеризации
├── test_features.py # Тесты feature encoding
└── test_explain.py  # Тесты explain
```

## Переменные окружения

Конфигурация через константы в `app/config.py`. Переменных окружения нет — всё захардкожено (хакатон).

Ключевые параметры:

| Параметр | Значение | Описание |
|----------|----------|----------|
| `MAX_RECOMMENDATIONS` | 25 | Макс постов в ленте |
| `COLD_START_THRESHOLD` | 5 | Просмотров для перехода в warm |
| `FRESHNESS_HALF_LIFE_HOURS` | 24 | Полураспад свежести |
| `EXPLORATION_RATIO` | 0.2 | Доля exploration в ленте |
| `MAX_PER_CLUSTER` | 5 | Макс постов из одного кластера |
| `FLUSH_INTERVAL_SECONDS` | 30 | Интервал сброса данных на диск |

## Деплой

- **Сервер:** NVIDIA T4, 4 vCPU, 16 ГБ RAM
- **Dev:** `http://158.160.18.178:8081`
- **Prod:** `http://158.160.18.178:8082`
- **Домен:** `https://ml.sparkday.win`
- CI: push в develop → образ `dev-latest`, тег → `latest`. Watchtower автообновляет контейнеры.
