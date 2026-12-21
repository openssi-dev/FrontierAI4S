#!/usr/bin/env bash
set -euo pipefail
umask 077
folder=$(mktemp -d /logs/verifier/.pde-XXXXXX)
trap 'rm -rf "$folder"' EXIT
python3 /tests/main_verifier.py --submission /workspace/submission --data /private/data \
  --output "$folder/scored" --timeout "${PDE_VERIFY_TIMEOUT:-2400}"
cp "$folder/scored/"{reward,report}.json /logs/verifier/
cp "$folder/scored/inference.log" /logs/verifier/
