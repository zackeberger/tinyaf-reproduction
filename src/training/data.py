"""Load audited BWH development tensors and stream held-out cohorts by shard."""

from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from python_model.features import LINEAR_WIDTHS, N_RR, RR, RR9_STATS, input_shapes, representation, rrstats9
from src.datasets.private.common import REPO, sha256
from src.datasets.private.waveform_shards import SHAPES, ShardStore

DEVELOPMENT = {"hospital": "bwh", "train": "train", "validation": "validation"}
TESTS = {"BWH-Test": ("bwh", "test"), "MGH": ("mgh", "external_test")}
TARGET = "AF_OR_AFL"
_NAMES = pa.array(list(SHAPES))
ID_COLUMNS = ["ecg_key", "empi", "hospital", "split", TARGET]


def audit(root, hospital):
    """Bind the cohort and shard index to the successful rebuild audit."""
    report = json.loads((root / "validation.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    specs = summary["stages"]
    cohort = f"{hospital}/07_final_cohort.parquet"
    manifest_hash = sha256(root / cohort)
    shard_hash = sha256(root / hospital / "waveforms/checksums.json")
    if (report["status"] != "passed" or not report["archive_complete"]
            or report["bwh_split_empi_overlap"] or report["retained_hospital_empi_overlap"]
            or report["pipeline_version"] != "sha256:" + sha256(REPO / "python_model/pipeline.py")
            or report["artifact_sha256"][cohort] != manifest_hash
            or specs["6"]["hospitals"][hospital]["export"]["checksums_sha256"] != shard_hash):
        raise ValueError(f"Invalid rebuild audit or input hash for {hospital}")
    return dict(root=str(root.resolve()), audit=sha256(root / "validation.json"),
                pipeline=report["pipeline_version"], manifest=manifest_hash, shards=shard_hash,
                counts=specs["7"]["hospitals"][hospital])


def required_shapes(names):
    shapes = {}
    for name in names:
        for key, shape in input_shapes(name).items():
            shapes[key] = max(shape, shapes.get(key, ()))
    return shapes


def waveform_shapes(shapes):
    """RRStats-9 needs the LR-RR prefix only while materializing each shard."""
    fields = {k: v for k, v in shapes.items() if k in SHAPES}
    if RR9_STATS in shapes:
        fields.setdefault(RR, (N_RR,))
    return fields


def _coordinates(locations):
    """Validate all three locations in Arrow before reducing to a shard and row."""
    if locations.null_count or not pc.all(pc.equal(pc.list_value_length(locations), len(SHAPES))).as_py():
        raise ValueError("Incomplete waveform locations")
    entries = [pc.list_element(locations, i) for i in range(len(SHAPES))]
    paths = [pc.struct_field(e, "shard_path") for e in entries]
    shard = pc.list_element(pc.split_pattern(paths[0], pattern="/"), 1)
    row = pc.struct_field(entries[0], "shard_row")
    names = [pc.struct_field(e, "representation") for e in entries]
    for i, (e, name, path) in enumerate(zip(entries, names, paths)):
        expected = pc.binary_join_element_wise("waveforms/", shard, "/", name, ".npy", "")
        if (name.null_count or path.null_count or pc.struct_field(e, "shard_row").null_count
                or not pc.all(pc.is_in(name, value_set=_NAMES)).as_py()
                or not path.equals(expected) or not row.equals(pc.struct_field(e, "shard_row"))
                or any(pc.any(pc.equal(name, other)).as_py() for other in names[:i])):
            raise ValueError("Invalid or inconsistent waveform locations")
    return shard, row


def metadata(root, hospital, splits, shapes, limits=None):
    """Project only selected rows and columns. Preserve manifest order within each split."""
    columns = list(ID_COLUMNS)
    if "rrstats" in shapes:
        columns += ["mean_rr_ms", "sdnn_ms"]
    waveforms = waveform_shapes(shapes)
    if waveforms:
        columns += ["n_beats", "waveform_locations"]
    pieces = []
    remaining = dict(limits) if limits else None
    file = pq.ParquetFile(Path(root) / hospital / "07_final_cohort.parquet")
    for batch in file.iter_batches(batch_size=65536, columns=columns):
        selected = batch.filter(pc.is_in(batch.column("split"), value_set=pa.array(splits)))
        if not selected.num_rows:
            continue
        frame = selected.select([k for k in columns if k != "waveform_locations"]).to_pandas()
        if waveforms:
            shards, rows = _coordinates(selected.column("waveform_locations"))
            frame["shard"] = shards.to_numpy(zero_copy_only=False)
            frame["row"] = rows.to_numpy()
        if remaining is not None:
            frame = pd.concat([frame[frame.split == k].head(n) for k, n in remaining.items()])
            for k, count in frame.split.value_counts().items():
                remaining[k] -= int(count)
        pieces.append(frame)
        if remaining is not None and not any(remaining.values()):
            break
    if not pieces:
        raise ValueError("Empty cohort")
    meta = pd.concat(pieces, ignore_index=True)
    if (set(meta.split) != set(splits) or not meta.hospital.eq(hospital).all()
            or meta[ID_COLUMNS].isna().any().any() or meta.ecg_key.duplicated().any()
            or not meta[TARGET].isin([False, True]).all()):
        raise ValueError("Invalid cohort keys, splits or labels")
    return meta


def blocks(root, hospital, meta, shapes):
    """Yield row positions and independent float32 blocks in shard order."""
    waveforms = waveform_shapes(shapes)
    groups = (meta.groupby("shard", sort=True).indices if waveforms
              else {None: np.arange(len(meta))})
    with (ShardStore(Path(root) / hospital, max_open=1) if waveforms else nullcontext()) as store:
        for key, positions in groups.items():
            part = meta.iloc[positions]
            values = {}
            if waveforms:
                values = store.read_rows(key, part.row.to_numpy(), part.ecg_key.to_numpy(), waveforms)
                for field in (RR, "beats"):
                    if field in values:
                        a = values[field]
                        valid = np.arange(a.shape[1]) < part.n_beats.to_numpy()[:, None]
                        if np.any(a[~valid] != 0) or (field == RR and np.any(a[valid] <= 0)):
                            raise ValueError(f"Bad padding or RR duration in shard {key}")
            if RR9_STATS in shapes:
                values[RR9_STATS] = rrstats9(torch.from_numpy(values[RR])).numpy()
                if RR not in shapes:
                    del values[RR]
            if "rrstats" in shapes:
                values["rrstats"] = part[["mean_rr_ms", "sdnn_ms"]].to_numpy(dtype=np.float32)
            if not all(np.isfinite(v).all() for v in values.values()):
                raise ValueError("Non-finite model inputs")
            yield positions, values


@dataclass
class Split:
    meta: pd.DataFrame
    features: dict
    target: torch.Tensor

    def __len__(self):
        return len(self.meta)

    @classmethod
    def create(cls, meta, shapes):
        y = torch.from_numpy(meta[TARGET].to_numpy(dtype=np.float32)).view(-1, 1)
        values = {k: torch.empty((len(meta), *shape), dtype=torch.float32) for k, shape in shapes.items()}
        return cls(meta[ID_COLUMNS].reset_index(drop=True), values, y)

    def batch(self, name, rows, device):
        select = lambda t: t[rows] if isinstance(rows, slice) else t.index_select(0, rows)
        inputs = {k: select(self.features[k]) for k in input_shapes(name)}
        if name in LINEAR_WIDTHS:
            args = (representation(name, inputs.get("beats"), inputs.get(RR), inputs.get(RR9_STATS)),)
        else:
            args = tuple(inputs.values())
        return (tuple(t.to(device, non_blocking=True) for t in args),
                select(self.target).to(device, non_blocking=True))


def development(root, names, *, limits=None, counts=None):
    """The fitter has no hospital or held-out split arguments."""
    shapes = required_shapes(names)
    meta = metadata(root, "bwh", ["train", "validation"], shapes, limits)
    splits = {}
    destinations = np.empty(len(meta), dtype=np.int64)
    for split in ("train", "validation"):
        part = meta[meta.split == split]
        if counts and not limits:
            check_counts(part, split, counts)
        destinations[part.index] = np.arange(len(part))
        splits[split] = Split.create(part, shapes)
    if set(splits["train"].meta.empi) & set(splits["validation"].meta.empi):
        raise ValueError("BWH development patient overlap")
    train = meta.split.eq("train").to_numpy()
    for pos, block in blocks(root, "bwh", meta, shapes):
        for split, keep in (("train", train[pos]), ("validation", ~train[pos])):
            dest = destinations[pos[keep]]
            for key, value in block.items():
                splits[split].features[key].numpy()[dest] = value[keep]
    return splits["train"], splits["validation"]


def check_counts(meta, split, counts):
    if (len(meta) != counts["split_recordings"][split]
            or meta.empi.nunique() != counts["split_patients"][split]):
        raise ValueError(f"Cohort count mismatch for {split}")
