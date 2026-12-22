# Baselines

Start with the [CNextU-Net training recipe](cnext_unet/README.md). Each
predictor publishes a package for the independent verifier. Learned models
train from random initialization. No weights are shipped.

| Predictor | Combined validation | Combined test |
| --- | ---: | ---: |
| [CNextU-Net starter](cnext_unet/RESULTS.md) | **0.364687** | **0.348425** |
| [Small U-Net smoke test](small_unet/RESULTS.md) | 0.304192 | 0.302760 |
| [Spatial mean](controls/control.py) | 0.320710 | 0.311055 |
| [Persistence](controls/control.py) | 0.312830 | 0.296204 |
