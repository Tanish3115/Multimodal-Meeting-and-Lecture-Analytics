FROM node:22-bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/render/project/src
COPY . .

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu . \
    && npm --prefix v1/frontend ci \
    && npm --prefix v1/frontend run build \
    && /opt/venv/bin/python v1/scripts/acquire_models.py asr nlp embeddings --max-gb 4

ENV PATH="/opt/venv/bin:${PATH}"
ENV PYTHONUNBUFFERED=1

CMD ["sh", "-c", "python -m alembic -c v1/backend/alembic.ini upgrade head && python v1/scripts/run.py --host 0.0.0.0 --port ${PORT:-10000}"]
