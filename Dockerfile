# Optional container image for NIDS Sentinel (local demo / deployment).
# Docker is NOT required for local Windows use - see README.md and setup.ps1.
FROM node:20-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NIDS_HOST=0.0.0.0 \
    NIDS_PORT=8000 \
    NIDS_DATA_DIR=/app/data \
    NIDS_MODELS_DIR=/app/models \
    NIDS_REPORTS_DIR=/app/reports \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend/ ./backend/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist
RUN mkdir -p /app/data /app/models /app/reports \
    && python backend/scripts/bootstrap_demo.py
EXPOSE 8000
# Serves the API and the built web UI on $PORT (Render) or $NIDS_PORT (local Docker, default 8000).
# The demo database and synthetic model are pre-built above; bootstrap is idempotent.
CMD ["sh", "-c", "python backend/scripts/bootstrap_demo.py && cd backend && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-${NIDS_PORT:-8000}}"]
