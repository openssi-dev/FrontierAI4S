#!/usr/bin/env bash
# Assemble a standalone submission without optimizer, training code or tests.
set -euo pipefail
CKPT=$1; OUT=$2; HERE=$(cd "$(dirname "$0")" && pwd)
[[ ! -e "$OUT" ]] || { echo "refusing to overwrite $OUT" >&2; exit 2; }
python - "$CKPT" "$OUT" "$HERE" <<'PYTHON'
import shutil
import sys
from pathlib import Path

import torch
import alphagenome_pytorch

source, output, here = map(Path, sys.argv[1:])
sys.path.insert(0, str(here))
from model import load_model

model = load_model(source, "cpu")
port = Path(alphagenome_pytorch.__file__).resolve().parent
output.mkdir(parents=True)
for name in ("model.py", "dataset.py", "predict.py", "perturb.py", "prediction_contract.py",
             "infer.sh", "perturb.sh"):
    shutil.copy2(here / name, output)
shutil.copytree(port, output / "alphagenome_pytorch",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copy2(port.parents[1] / "LICENSE", output / "LICENSE.alphagenome-pytorch")
torch.save(dict(architecture="alphagenome-full", model=model.state_dict()), output / "last.pt")
print(f"Packaged {sum(p.numel() for p in model.parameters()):,} parameters")
PYTHON
chmod 755 "$OUT/infer.sh" "$OUT/perturb.sh"
cat > "$OUT/README.md" <<README
# AlphaGenome reference submission

Full-resolution human AlphaGenome with a 128 bp trunk and a 1 bp decoder.
The training checkpoint was \`$(basename "$CKPT")\` (SHA-256 \`$(sha256sum "$CKPT" | cut -d' ' -f1)\`).
The exported weights are in \`last.pt\`. Run \`infer.sh\` for tracks and \`perturb.sh\`
for paired sequences. V5 scoring uses the v4 track and v1 perturbation formats.
README
