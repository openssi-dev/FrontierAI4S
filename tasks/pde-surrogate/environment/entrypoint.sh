#!/usr/bin/env bash
set -euo pipefail
python3 /workspace/corpus/prepare_training.py /workspace/data
exec "$@"
