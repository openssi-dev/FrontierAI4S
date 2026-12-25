"""Optional CPU smoke check for the fixed-work starter. Requires PyTorch and local sockets."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from test_v4_protein_sequence import TASK_DIR, _build_synthetic_benchmark, _build_tune


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class StarterStepsTest(unittest.TestCase):
    def test_mid_epoch_resume(self):
        import torch
        sys.path.insert(0, str(TASK_DIR / "environment/baseline/starter"))
        try:
            import train
        finally:
            sys.path.pop(0)
        esm2 = train.esm2
        seqs = ["G"*71, "L"*68, "Z"*42, "MT"*74, "Y"*75, "?X"*25]
        self.assertTrue(torch.equal(esm2.encode_batch(seqs, "cpu"), esm2.pad_batch(
            [esm2.encode(s, 1024) for s in seqs], "cpu")))

        def fresh():
            torch.manual_seed(0)
            return esm2.Model(1, 32, 2)

        def run(model, state=None):
            return train.pretrain(model, seqs, torch.device("cpu"), 165, 4e-4, 0, 50,
                                  path, state, save_every=2, token_target=1400)

        save = train.save_checkpoint

        def capture(path, model, optimizer, phase, elapsed, extra):
            if extra["step"] == 6:
                save(path, model, optimizer, phase, elapsed, extra)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                train, "save_checkpoint", capture):
            path = Path(tmp) / "pretrain.pt"
            reference = fresh()
            tokens, _, steps = run(reference)
            for legacy in (False, True):
                model = fresh()
                state = train.load_checkpoint(path, model)
                if legacy:
                    del state["extra"]["mask_rng"]
                resumed_tokens, _, resumed_steps = run(model, state)
                self.assertEqual((tokens, steps), (resumed_tokens, resumed_steps))
                torch.testing.assert_close(reference.state_dict(), model.state_dict(),
                                           rtol=0, atol=0)

    def test_single_and_three_rank_global_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public, private = _build_synthetic_benchmark(root)
            for split in ("fit", "tune"):
                _build_tune(public, private, root / split)
            (root / "stats.json").write_text('{"ppi_affinity":{"std":2.5}}')
            (root / "pretrain").mkdir()
            # Two examples force one empty MLM shard. A batch has 164 non-pad tokens.
            (root / "pretrain/uniref50_subset.fasta").write_text(
                ">a\n" + "ACDEFGHIKLMNPQ" * 5 + "\n>b\n" + "M" * 90 + "\n")
            runs = []
            for world in (1, 3):
                out = root / str(world)
                cmd = [sys.executable]
                if world > 1:
                    cmd.extend(["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=3"])
                cmd.extend([str(TASK_DIR / "environment/baseline/starter/train.py"),
                            "--data", str(root), "--out", str(out), "--pretrain-tokens", "490",
                            "--finetune-steps", "10", "--eval-every", "6"])
                subprocess.run(cmd, check=True, timeout=240,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"))
                record = json.loads((out / "training_history.json").read_text())
                self.assertEqual(record["mlm_steps"], 3)
                self.assertEqual(record["notes"]["pretrain_tokens"], 492)
                self.assertEqual(record["notes"]["world_size"], world)
                self.assertEqual([x["step"] for x in record["history"]], [6, 10])
                self.assertTrue((out / "model.pt").is_file())
                runs.append(record["history"])
            for single, parallel in zip(*runs):
                self.assertAlmostEqual(single["tune_reward"], parallel["tune_reward"], places=5)


if __name__ == "__main__":
    unittest.main()
