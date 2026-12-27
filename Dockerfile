# The web app in a container. Research demo: never for real patients. Render builds this (render.yaml).
#   docker build -t fever-rash-triage .
#   docker run --rm -p 127.0.0.1:8765:8765 --env-file .env fever-rash-triage
# Run locally, publish the port on the host's loopback only (127.0.0.1:...): there is no password unless TRIAGE_PASSWORD is set.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml requirements.lock ./
COPY src ./src
RUN pip install -r requirements.lock -e ".[live]"
COPY configs ./configs
COPY data/calls_web ./data/real/calls

RUN useradd --create-home --uid 10001 triage && mkdir -p cache logs runs && chown -R triage cache logs runs configs
USER triage
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8765/api/health', headers={'Host':'localhost'})).status == 200 else 1)"
CMD ["python", "-m", "triage", "live", "--host", "0.0.0.0", "--port", "8765", "--no-laya"]
