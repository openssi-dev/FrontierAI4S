"""Consecutive queries must release the previous pair's embeddings."""
from types import SimpleNamespace
import weakref

import pandas as pd
import torch

import perturb


def test_consecutive_splice_queries_release_embeddings(tmp_path, monkeypatch):
    previous = []

    class Model:
        net = SimpleNamespace()

        def embeddings(self, dna, sites):
            assert sites
            assert all(ref() is None for ref in previous)
            tensors = (torch.ones(2, 1, 4), torch.zeros(1), torch.zeros(1))
            previous[:] = [weakref.ref(t) for t in tensors]
            return tensors

        def logits(self, base):
            return base.transpose(1, 2)

    monkeypatch.setattr(perturb, "START", 0)
    monkeypatch.setattr(perturb, "load_model", lambda *args: Model())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(perturb.pysam, "FastaFile", lambda path: None)
    monkeypatch.setattr(perturb, "sequences", lambda fasta, row: ("ACGT", "ATGT"))
    queries = tmp_path / "queries.parquet"
    pd.DataFrame([dict(perturbation_id=str(i), families=["splice_sites"],
                       splice_start=0, splice_end=4) for i in range(2)]).to_parquet(queries)
    perturb.main(tmp_path, tmp_path, tmp_path / "unused.pt", queries)
    assert previous and all(ref() is None for ref in previous)
