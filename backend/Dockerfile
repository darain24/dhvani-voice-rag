FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY app ./app
COPY data/index/chunks.jsonl ./data/index/chunks.jsonl
COPY data/index/chunks-full.jsonl.gz ./data/index/chunks-full.jsonl.gz
COPY data/index/embeddings-*.npy ./data/index/
RUN pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cpu \
      'torch==2.13.0+cpu' \
    && pip install --no-cache-dir '.[ml]'
ENV CORPUS_PATH=/app/data/index/chunks.jsonl FULL_CORPUS_PATH=/app/data/index/chunks-full.jsonl.gz TRACE_DB_PATH=/tmp/runs.db
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--loop", "asyncio", "--host", "0.0.0.0", "--port", "8000"]
