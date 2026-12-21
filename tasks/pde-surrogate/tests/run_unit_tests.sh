#!/usr/bin/env bash
set -euo pipefail
task=$(cd "$(dirname "$0")/.." && pwd)
cd "$task"
python -m pytest -q tests
