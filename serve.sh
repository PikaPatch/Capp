#!/bin/sh
# Run the local stack in the foreground. Ctrl-C stops services started here.
set -eu
cd "$(dirname "$0")"
capp=$(pwd)
runtime="$capp/Redis/runtime"
mkdir -p "$runtime"
chmod 700 "$runtime"
redis_pid=
worker_pid=
api_pid=
cleanup() {
    for pid in "$api_pid" "$worker_pid"; do
        if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    for pid in "$api_pid" "$worker_pid"; do
        if [ -n "$pid" ]; then wait "$pid" || true; fi
    done
    if [ -n "$redis_pid" ]; then
        kill -TERM "$redis_pid" 2>/dev/null || true
        wait "$redis_pid" || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
redis_url=${CAPP_REDIS:-redis://127.0.0.1:6381}
redis_ping() {
    CAPP_REDIS_CHECK="$1" .venv/bin/python -c \
        'import os, redis; redis.Redis.from_url(os.environ["CAPP_REDIS_CHECK"]).ping()' \
        >/dev/null 2>&1
}
if ! redis_ping "$redis_url"; then
    if [ -n "${CAPP_REDIS:-}" ] || ! command -v redis-server >/dev/null 2>&1; then
        echo 'Redis is unavailable. Start it with docker compose up -d redis or set CAPP_REDIS to a running server.' >&2
        exit 1
    fi
    redis-server "$capp/Redis/capp.conf" --dir "$runtime" > "$runtime/redis.log" 2>&1 &
    redis_pid=$!
    until redis_ping "$redis_url"; do
        kill -0 "$redis_pid"
        sleep .2
    done
fi
.venv/bin/python -m controller.recover
.venv/bin/celery -A controller.tasks:app worker --pool=solo --concurrency=1 --loglevel=INFO > "$runtime/worker.log" 2>&1 &
worker_pid=$!
.venv/bin/uvicorn controller.api:api --host 127.0.0.1 --port "${CAPP_PORT:-8011}" > "$runtime/api.log" 2>&1 &
api_pid=$!
printf 'Capp API on http://127.0.0.1:%s/docs\n' "${CAPP_PORT:-8011}"
while kill -0 "$api_pid" 2>/dev/null && kill -0 "$worker_pid" 2>/dev/null; do sleep 1; done
exit 1
