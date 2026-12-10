FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    RAGFORGE_LEARN_DIR=/app/docs/learn \
    RAGFORGE_WORKSPACE=/data/workspace.json

COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
ARG EXTRAS=api,parsers
RUN pip install --no-cache-dir ".[${EXTRAS}]" \
    && groupadd --gid 10001 ragforge \
    && useradd --uid 10001 --gid ragforge --no-create-home --shell /usr/sbin/nologin ragforge \
    && mkdir /data \
    && chown ragforge:ragforge /data

COPY docs/learn/ docs/learn/
USER ragforge
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=3s --start-period=15s \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/health', timeout=2)"
CMD ["uvicorn", "ragforge.api:from_environment", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
