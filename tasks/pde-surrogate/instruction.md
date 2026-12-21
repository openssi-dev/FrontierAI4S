# PDE Surrogate

Develop one shared predictor using the simulation training corpus mounted at `/workspace/data`. Read its `training-split.json` and the rollout contract. Train from scratch on the listed simulation trajectories across 19 dataset IDs. This source constraint applies to weight updates, objectives, distillation, calibration and fitted normalization.

Use the official aggregate validation reward to choose architectures, hyperparameters, physics assumptions, checkpoints and rollout strategies. A maximum of five distinct submitted packages may be scored. Request feedback with `python /workspace/evaluation/request_feedback.py` and read the JSON receipt in `/workspace/feedback/responses`. The verifier scores the held-out hybrid test separately after you freeze the package.

The verifier provides a four-frame context and asks for later fields. Eight PDE families use simulation cases. Diffusion, Fisher–KPP, Kolmogorov Flow and Korteweg–de Vries use experimental measurements. Read the case metadata and account for any observation masks and physical forecast leads. Return the requested fields in the supplied shape and units, including `(K,1,X,1)` for one-dimensional KdV surface elevation. Publish one package at `/workspace/submission` with parameters fixed throughout inference.

The channel-shared starter is available at `/workspace/baseline/starter`. Work under `/workspace/research`. Record architecture decisions, source use, and validation submissions in the package.
