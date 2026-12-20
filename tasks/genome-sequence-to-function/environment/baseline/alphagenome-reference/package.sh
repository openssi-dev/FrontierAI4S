#!/usr/bin/env bash
# package.sh CHECKPOINT OUT_DIR
# Assemble a self-contained submission from a trained reference checkpoint: this baseline's model
# code, predict/perturb entry points and the weights as last.pt. Unit tests are left out.
set -euo pipefail
CKPT=$1; OUT=$2; HERE=$(cd "$(dirname "$0")" && pwd)
[[ ! -e "$OUT" ]] || { echo "refusing to overwrite $OUT" >&2; exit 2; }
mkdir -p "$OUT/reference"
cp "$HERE"/{predict.py,perturb.py,prediction_contract.py,infer.sh,perturb.sh} "$OUT/"
cp -r "$HERE/reference/alphagenome_50m" "$OUT/reference/"
cp "$HERE/reference/__init__.py" "$OUT/reference/"
rm -rf "$OUT/reference/alphagenome_50m/tests" "$OUT/reference/alphagenome_50m/__pycache__"
chmod 755 "$OUT/infer.sh" "$OUT/perturb.sh"
params=$(python - "$CKPT" "$OUT" "$HERE" <<'PYTHON'
import sys
from pathlib import Path
import shutil
import torch

source, output, here = map(Path, sys.argv[1:])
payload = torch.load(source, map_location="cpu", weights_only=True)
if payload.get("architecture") == "alphagenome-full":
    import alphagenome_pytorch
    port = Path(alphagenome_pytorch.__file__).resolve().parent
    shutil.copy2(here / "full_model.py", output)
    shutil.copytree(port, output / "alphagenome_pytorch",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    license_path = port.parents[1] / "LICENSE"
    shutil.copy2(license_path, output / "LICENSE.alphagenome-pytorch")
    torch.save(dict(architecture=payload["architecture"], model=payload["model"]), output / "last.pt")
else:
    shutil.copy2(source, output / "last.pt")
print(sum(v.numel() for v in payload["model"].values()))
PYTHON
)
cat > "$OUT/README.md" <<README
# alphagenome-reference (task baseline)

The reference model contains ${params} state elements in \`last.pt\`. \`infer.sh\` writes contract-v4 track predictions and
\`perturb.sh\` the A/B perturbation outputs. Source checkpoint: \`$(basename "$CKPT")\`
(sha256 $(sha256sum "$CKPT" | cut -c1-16)…). This is the baseline to beat.
README
echo "packaged $CKPT -> $OUT ($params parameters)"
