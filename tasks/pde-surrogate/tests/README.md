# Verification

From the task directory, use Python 3.12 and run:

```bash
python -m pip install -r tests/requirements.txt
tests/run_unit_tests.sh
```

The checks cover simulation split membership and integrity, measurement observation operators, dimensional and masked scoring, package provenance and the validation reply format. The [Harbor smoke check](../environment/data/MATERIALIZE.md#harbor-smoke-check) uses the complete held-out cohort and checks deterministic replay inside the Linux verifier.
