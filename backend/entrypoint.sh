#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/workspace:/workspace/backend:${PYTHONPATH:-}"

if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
  echo "Applying Alembic database migrations..."
  alembic -c /workspace/backend/alembic.ini upgrade head
fi

exec "$@"
