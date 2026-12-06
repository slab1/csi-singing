FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY schemas ./schemas

RUN pip install --no-cache-dir -e ".[backend,llm]"

ENV CSI_UPLOAD_DIR=/data/uploads \
    CSI_CACHE_DIR=/data/llm_cache

EXPOSE 3000
CMD ["uvicorn", "csi.backend.app:app", "--host", "0.0.0.0", "--port", "3000"]
