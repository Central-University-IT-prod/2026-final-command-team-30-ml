FROM python:3.12-slim

WORKDIR /app

# gcc нужен для сборки hdbscan (Cython-расширения)
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Сначала torch CPU-only (без CUDA, экономия ~2 ГБ)
RUN pip install --no-cache-dir torch --extra-index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Убираем компилятор после сборки — уменьшаем образ
RUN apt-get purge -y gcc g++ && apt-get autoremove -y

# Предзагрузка SBERT модели в образ
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"

COPY . .

# Директория для данных
RUN mkdir -p /app/data

EXPOSE 8081

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8081"]
