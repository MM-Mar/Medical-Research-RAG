FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir .

COPY app/ ./app/
COPY data/ ./data/
COPY scripts/ ./scripts/
COPY run.py .

EXPOSE 8000

CMD ["python", "run.py", "api", "--host", "0.0.0.0", "--port", "8000"]
