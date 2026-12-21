# Starter

The channel-shared U-Net uses four context frames and rolls out each requested channel with shared weights. It fits normalization statistics from the simulation training view. Experimental case inputs supply observation-space context statistics. The KdV prediction keeps the single transverse storage slot.

Inside the agent workspace, train on the mounted simulation ranges and publish the frozen package:

```bash
python /workspace/baseline/starter/train.py \
  --data /workspace/data --manifest /workspace/data/training-split.json \
  --out /workspace/research/starter --steps 800 --batch 4 --width 32 --crop 96
python /workspace/baseline/publish_starter.py /workspace/research/starter /workspace/submission
```

The [persistence package](../../data/MATERIALIZE.md#harbor-smoke-check) runs without training and checks the submission path across the complete evaluation set.
