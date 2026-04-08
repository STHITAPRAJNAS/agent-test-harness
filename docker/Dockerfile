# Agent Test Harness — containerised eval runner
# Usage:
#   docker build -t agent-eval -f docker/Dockerfile .
#   docker run --rm \
#     -e GOOGLE_API_KEY=your_key \
#     -v $(pwd)/evals:/app/evals:ro \
#     -v $(pwd)/eval-results:/app/eval-results \
#     agent-eval run /app/evals/ --agent my_module.agent

FROM python:3.11-slim AS base

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install harness (without extras — keep image lean)
COPY pyproject.toml ./
COPY harness/ ./harness/

RUN pip install --no-cache-dir -e ".[adk]"

# Default volumes
VOLUME ["/app/evals", "/app/eval-results", "/app/agent"]

# Environment
ENV HARNESS_REPORT__OUTPUT_DIR=/app/eval-results
ENV PYTHONPATH=/app/agent:/app

ENTRYPOINT ["agent-eval"]
CMD ["--help"]
