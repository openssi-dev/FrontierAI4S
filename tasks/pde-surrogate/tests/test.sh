#!/usr/bin/env bash
# Harbor verification entry point. Data are bound read-only at /private/data (a root-only directory,
# so a package running as the runner uid cannot regenerate the truth from it), the submission at
# /workspace/submission; the split manifests are baked into /tests. PDE_SURROGATE_SPLIT_MANIFEST
# selects /tests/split_smoke.json for a plumbing run on the reduced release.
set -euo pipefail
mode=${PDE_EVALUATION_MODE:-combined}
data=${PDE_SURROGATE_VERIFIER_DATA:-/private/data}
experiment=$data/experimental/test
if [[ $mode == auto ]]; then mode=combined; fi
if [[ $mode != simulation && ! -s $experiment/manifest.json ]]; then
  echo "Missing $experiment/manifest.json. Run runner/prepare.sh pde-surrogate DATA_ROOT." >&2
  exit 2
fi
exec python3 /tests/evaluate.py --mode "$mode" --submission /workspace/submission \
  --simulation-data "$data" --experiment "$experiment" \
  --manifest "${PDE_SURROGATE_SPLIT_MANIFEST:-/tests/split.json}" --output /logs/verifier \
  --timeout "${PDE_SURROGATE_INFERENCE_TIMEOUT_SECONDS:-14400}"
