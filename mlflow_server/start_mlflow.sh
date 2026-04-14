#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${PROJECT_ROOT}/.env"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "ERROR: ${ENV_FILE} not found" >&2
  exit 1
fi

set -a
source "${ENV_FILE}"
set +a

DB_HOST="${MLFLOW_DB_HOST:-${DB_DESTINATION_HOST:-}}"
DB_PORT="${MLFLOW_DB_PORT:-${DB_DESTINATION_PORT:-}}"
DB_NAME="${MLFLOW_DB_NAME:-${DB_DESTINATION_NAME:-}}"
DB_USER="${MLFLOW_DB_USER:-${DB_DESTINATION_USER:-}}"
DB_PASSWORD="${MLFLOW_DB_PASSWORD:-${DB_DESTINATION_PASSWORD:-}}"

: "${DB_HOST:?ERROR: MLFLOW_DB_HOST or DB_DESTINATION_HOST not set}"
: "${DB_PORT:?ERROR: MLFLOW_DB_PORT or DB_DESTINATION_PORT not set}"
: "${DB_NAME:?ERROR: MLFLOW_DB_NAME or DB_DESTINATION_NAME not set}"
: "${DB_USER:?ERROR: MLFLOW_DB_USER or DB_DESTINATION_USER not set}"
: "${DB_PASSWORD:?ERROR: MLFLOW_DB_PASSWORD or DB_DESTINATION_PASSWORD not set}"
: "${MLFLOW_S3_ENDPOINT_URL:?ERROR: MLFLOW_S3_ENDPOINT_URL not set}"
: "${AWS_ACCESS_KEY_ID:?ERROR: AWS_ACCESS_KEY_ID not set}"
: "${AWS_SECRET_ACCESS_KEY:?ERROR: AWS_SECRET_ACCESS_KEY not set}"

ARTIFACT_ROOT="${MLFLOW_ARTIFACT_ROOT:-}"
if [[ -z "${ARTIFACT_ROOT}" ]]; then
  S3_BUCKET="${S3_BUCKET_NAME:-${AWS_BUCKET_NAME:-${MLFLOW_S3_BUCKET:-}}}"
  : "${S3_BUCKET:?ERROR: S3_BUCKET_NAME or MLFLOW_ARTIFACT_ROOT not set}"
  ARTIFACT_ROOT="s3://${S3_BUCKET}/mlflow"
fi

TRACKING_HOST="${MLFLOW_SERVER_HOST:-0.0.0.0}"
TRACKING_PORT="${MLFLOW_SERVER_PORT:-5000}"
TRACKING_WORKERS="${MLFLOW_SERVER_WORKERS:-1}"
BACKEND_STORE_URI="postgresql+psycopg2://${DB_USER}:${DB_PASSWORD}@${DB_HOST}:${DB_PORT}/${DB_NAME}?sslmode=require&options=-csearch_path%3Dmlflow_tracking"

echo "Applying MLflow database migrations..."
mlflow db upgrade "${BACKEND_STORE_URI}"

echo "Starting MLflow Tracking Server and Model Registry"
echo "Backend store: PostgreSQL"
echo "Artifact root: ${ARTIFACT_ROOT}"
echo "Tracking host: ${TRACKING_HOST}"
echo "Tracking port: ${TRACKING_PORT}"

exec mlflow server \
  --backend-store-uri "${BACKEND_STORE_URI}" \
  --default-artifact-root "${ARTIFACT_ROOT}" \
  --no-serve-artifacts \
  --host "${TRACKING_HOST}" \
  --port "${TRACKING_PORT}" \
  --workers "${TRACKING_WORKERS}" \
  --gunicorn-opts "--timeout 60"
   
