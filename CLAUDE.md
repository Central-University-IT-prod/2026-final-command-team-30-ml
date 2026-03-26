# CLAUDE.md — ML-сервис

## Продукт
Sparkday — соцсеть с предсказаниями на XP. ML отвечает за персонализацию ленты: какие посты показывать пользователю на основе его действий.


## Стек
FastAPI, Python 3.12. Хранение профилей — JSON-файл (хакатон). GPU не требуется для основного алгоритма.

## Запуск
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8081 --reload
python -m pytest tests/ -v
```

## Порядок работы
**После каждого эндпоинта / фичи / изменения:**
1. Написать тест на то что сделал
2. Запустить `python -m pytest tests/ -v`
3. Если тесты красные — починить, не идти дальше
4. Проверить что сервер стартует: `uvicorn app.main:app --port 8081`
5. Только потом переходить к следующей задаче

Не накапливай фичи без тестов. Каждый коммит = рабочее состояние.

## Сервер и GPU
- NVIDIA T4 · 4 vCPU · 16 ГБ RAM · ~40 GB диск
- IP: 158.160.18.178. ml-dev :8081, ml-prod :8082
- Домен: ml.sparkday.win
- Оба контейнера шарят одну GPU.
- Docker-compose: `/opt/ml/docker-compose.yml`

**Thompson Sampling работает на CPU** — GPU не нужен. Dockerfile: `python:3.12-slim`.

<<<<<<< HEAD
**Если останется время** — GPU можно задействовать для бонусных фич:
- LLM-подводки к контенту (`Qwen2.5-1.5B`, ~3GB VRAM) — персональный текст "Ты интересуешься криптой — вот свежий прогноз"
- Sentence embeddings (`all-MiniLM-L6-v2`, ~400MB) — similarity между профилем и текстом поста вместо матчинга по тегам
=======
>>>>>>> develop

## Инфра
- Backend dev (158.160.25.171) вызывает :8081, prod (158.160.31.115) вызывает :8082
- CI: MR → pytest (на CPU, без GPU), push develop → образ dev-latest, тег → latest. Watchtower.
- Git: `feature/xxx → develop (MR) → main + тег (MR)`

## Git-воркфлоу

### Ветки
- `main` — продакшн. Только через мерж из develop. Никогда не пушить напрямую.
- `develop` — основная ветка разработки. Сюда мержатся фичи через MR.
- `feature/xxx`, `fix/xxx` — рабочие ветки, создаются от develop.

### Новая фича
```bash
git checkout develop && git pull origin develop
git checkout -b feature/название-фичи
# пишем код + тесты
git add . && git commit -m "feat: описание"
git push origin feature/название-фичи
# → MR в develop через GitLab
```

### Фикс бага
```bash
git checkout develop && git pull origin develop
git checkout -b fix/название-бага
# фиксим + тесты
git add . && git commit -m "fix: описание"
git push origin fix/название-бага
# → MR в develop через GitLab
```

### Мелкие инфра-правки (CI, доки, конфиги)
Допустимо пушить в develop напрямую. Для кода — всегда через feature-ветку.

### Коммит-сообщения
Формат: `тип: описание`

| Тип | Когда |
|-----|-------|
| `feat` | Новая фича, эндпоинт |
| `fix` | Баг-фикс |
| `refactor` | Рефакторинг без изменения поведения |
| `ci` | CI, Dockerfile |
| `docs` | Документация |
| `test` | Тесты |
| `chore` | Зависимости, конфиги |

### Релиз
```bash
git checkout main && git pull origin main
git merge develop && git push origin main
git tag v1.0.0 && git push origin v1.0.0
```
Версия по semver: `v{мажор}.{минор}.{патч}`

### Правила
1. Никогда `git push --force` на develop/main
2. Перед работой всегда `git pull origin develop`
3. Сначала определи текущую ветку через `git branch`
4. Не создавай тегов без явной просьбы
5. Не мержи develop в main без явной просьбы

---


## Логи
```bash
ssh ubuntu@158.160.18.178
cd /opt/ml
sudo docker compose logs -f ml-dev
nvidia-smi
```
