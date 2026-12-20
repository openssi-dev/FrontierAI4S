import numpy as np
import pandas as pd
import zarr

from dataset import AlphaGenomeDataset, DENSE_FAMILIES, normalize_splice_positions


def test_nested_arrow_splice_positions_are_normalized():
    nested = np.empty(4, dtype=object)
    for index in range(4):
        nested[index] = np.arange(512, dtype=np.int32) + index
    observed = normalize_splice_positions(nested)
    assert observed.shape == (4, 512)
    assert observed.dtype == np.int64


def test_inference_dataset_needs_no_labels_or_splice_positions(tmp_path):
    public = tmp_path / "public"
    public.mkdir(parents=True)
    pd.DataFrame([{
        "example_id": "example", "split": "test", "chromosome": "chr1",
        "input_start": 0, "input_end": 8, "input_pad_left": 0,
        "input_pad_right": 0, "target_start": 2, "target_end": 6,
    }]).to_parquet(public / "test.parquet", index=False)
    pd.DataFrame({
        "tensor_index": np.arange(734),
        "junction_channel_half": np.repeat([0, 1], 367),
    }).to_parquet(public / "junction_tracks.parquet", index=False)
    dataset = AlphaGenomeDataset(tmp_path, "test", include_targets=False)
    dataset._sequence = lambda row: (np.zeros((8, 4), np.float32), np.ones(8, bool))
    sample = dataset[0]
    assert set(sample) == {"example_id", "dna", "input_mask", "junction_track_halves"}


def test_training_dataset_reads_scoring_part_at_item_index(tmp_path):
    (tmp_path / "public").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "scoring/train").mkdir(parents=True)
    positions = np.full((4, 512), -1, dtype=np.int32)
    positions[0, 0], positions[1, 0] = 10, 20
    public = pd.DataFrame([{
        "example_id": "example", "split": "train", "chromosome": "chr1",
        "input_start": 0, "input_end": 8, "input_pad_left": 0,
        "input_pad_right": 0, "target_start": 2, "target_end": 6,
    }])
    public.to_parquet(tmp_path / "public/train.parquet", index=False)
    pd.DataFrame({
        "tensor_index": np.arange(734),
        "junction_channel_half": np.zeros(734, dtype=np.int8),
    }).to_parquet(tmp_path / "public/junction_tracks.parquet", index=False)
    pd.DataFrame([{
        "example_id": "example", "target_shard": "targets/train/part.zarr",
        "target_group": "examples/example", "splice_site_positions": positions.tolist(),
    }]).to_parquet(tmp_path / "labels/train.parquet", index=False)
    pd.DataFrame([{
        "example_id": "example", "donor_position": 10, "acceptor_position": 20,
        "track": 0, "target_value": 3.0, "valid": True,
    }]).to_parquet(tmp_path / "scoring/train/part-000000.parquet", index=False)
    group = zarr.open_group(str(tmp_path / "targets/train/part.zarr"), mode="w")
    example = group.create_group("examples/example")
    for family in DENSE_FAMILIES:
        example.create_dataset(f"{family}/values", data=np.zeros((1, 1), np.float32))
        example.create_dataset(f"{family}/mask", data=np.ones((1, 1), bool))
    example.create_dataset("splice_sites/values", data=np.zeros((4, 4), np.float32))
    example.create_dataset("splice_site_usage/positions", data=np.array([0], np.int32))
    example.create_dataset("splice_site_usage/values", data=np.zeros((1, 1), np.float32))
    example.create_dataset("splice_site_usage/mask", data=np.ones((1, 1), bool))
    for name, data in {
        "row": np.array([0], np.int32), "column": np.array([0], np.int32),
        "track": np.array([0], np.int32), "value": np.array([3], np.float32),
        "site_positions": positions,
    }.items():
        example.create_dataset(f"splice_junctions/{name}", data=data)
    example.create_dataset("contact_maps/upper_triangle", data=np.zeros((1, 1), np.float32))
    example.create_dataset("contact_maps/mask", data=np.ones((1, 1), bool))
    dataset = AlphaGenomeDataset(tmp_path, "train", include_targets=True)
    dataset._sequence = lambda row: (np.zeros((8, 4), np.float32), np.ones(8, bool))
    sample = dataset[0]
    assert sample["junction_scoring"]["target_value"].tolist() == [3.0]
