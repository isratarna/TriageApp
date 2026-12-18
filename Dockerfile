# Live test server in a container (CPU). Research demo: never for real patients.
#   docker build -t fever-rash-triage .
#   docker run --rm -p 127.0.0.1:8765:8765 -v "$PWD/models:/app/models:ro" \
#       -e TRIAGE_LAYA_CHECKPOINT=/app/models/laya-tiny-bn-v1 fever-rash-triage
# Publish the port on the host's loopback only (127.0.0.1:...): the server trusts localhost.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml requirements.lock ./
COPY src ./src
RUN pip install -e ".[train,live]" PyYAML jsonschema numpy scipy matplotlib
COPY configs ./configs
COPY data ./data
COPY docs ./docs

RUN useradd --create-home --uid 10001 triage && mkdir -p cache logs runs && chown -R triage cache logs runs
USER triage
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8765/api/health', headers={'Host':'localhost'})).status == 200 else 1)"
CMD ["python", "-m", "triage", "live", "--host", "0.0.0.0", "--port", "8765"]
