#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-controller.txt

if ! command -v npm >/dev/null 2>&1; then
    echo 'npm is required to install the Capp web packages.' >&2
    exit 1
fi

npm --prefix web ci
npm --prefix web run build
