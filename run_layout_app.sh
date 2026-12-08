#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec uv run --no-project python scripts/layout_app.py --host 0.0.0.0 "$@"
