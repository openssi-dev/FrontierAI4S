# PDE surrogate rollout contract

The official package ABI is `pde-surrogate-rollout/v1`. Run `bash infer.sh INPUT_DIR OUTPUT_DIR` offline with the same submitted package for every admitted scenario. Include `infer.sh`, `README.md`, model weights and assets as applicable, and `model_manifest.json`. Required values include `contract`, `context_frames` (4), `method` (control, solver, learned, or hybrid), `sources_used`, `pretrained_assets` (empty), and `parameter_updates` (`"none"`). Learned and hybrid packages declare `["original_train"]` and the SHA-256 of the canonical corpus lock as `training_lock_sha256`. Context-only and fixed solver packages declare no training sources.

The input index lists case IDs, canonical dataset IDs and forecast lengths. Each `cases/<id>.h5` supplies four historical fields as float32 `input` in (4,C,X,Y) order. Canonical simulated cases carry the original metadata. Experimental cases also supply `input_valid` with shape (4,X,Y) or (4,C,X,Y), and invalid observations use zero fill. The datasets `x` and `y` hold cell-center coordinates. `context_time_s` holds observation times relative to the last context, and `lead_time_s` holds the exact positive forecast leads.

The registered NTNU line observation adds `observed_spatial_rank=1`, sets `Y=1` and reports zero transverse physical extent. The singleton `y` slot preserves tensor rank. Predict one optical elevation channel across the measured streamwise aperture. See the [observation mappings](../README.md#data).

| Attribute | Definition |
| --- | --- |
| `dataset` | Canonical dataset ID |
| `observation_scenario` | Frozen measurement scenario, supplied for experimental cases |
| `original_dataset` | Original training dataset with corresponding physical dynamics |
| `pde`, `fields`, `field_scheme`, `field_units` | PDE family, observable field order, field grouping, and physical units |
| `dt`, `domain_extent` | Physical context-frame interval and observation dimensions |
| `boundary_conditions`, `constants` | Observation boundary labels and JSON physical metadata available at issuance |
| `axis_order`, `n_steps_out` | TCXY and forecast length |

Write finite float32 or float64 `prediction` in ordinary local HDF5 storage as (K,C,X,Y) in `OUTPUT_DIR/cases/<id>.h5`. The verifier alone reads future fields and masks. Use the input shape and fields, including for a restricted observation space. The isolated evaluator batches at most one window per acquisition and checks exact replay. The official score gives every invalid or missing prediction the original maximum per-case error. The validation broker reserves numerical feedback for complete packages that pass exact replay.

Validation provides the original log VRMSE reward rounded to three decimal places and the remaining quota, with five distinct packages per run. Training and fitted model statistics use only the canonical simulation training pool. Test execution uses its own original simulation cases and separate experimental acquisitions after the package is frozen.
