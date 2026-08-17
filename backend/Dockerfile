FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY app ./app
COPY data/sample_corpus.jsonl ./data/sample_corpus.jsonl
RUN pip install --no-cache-dir '.[ml]'
ENV CORPUS_PATH=/app/data/sample_corpus.jsonl TRACE_DB_PATH=/tmp/runs.db
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
