FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir setuptools==84.2.1 wheel==0.48.0 \
    && pip install --no-cache-dir --no-build-isolation ".[dev]"

CMD ["python", "-c", "import src; print('Loaded models:', ', '.join(src.__all__))"]
