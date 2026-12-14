"""A self-contained experiment directory, including its scientific inputs."""

import csv
import hashlib
from importlib.metadata import version
from pathlib import Path
import json
import os
import platform
import subprocess

import torch

from python_model.features import N_RR, RR, RR9_MODELS, input_shapes
from python_model.models.tinyaf import RR_MEAN, RR_STD
from src.datasets.private.common import REPO, sha256, write_json


def read(path):
    return json.loads(Path(path).read_text())


def atomic_save(path, state):
    temp = path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(path)


def save_table(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as fp:
        table = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    temp.replace(path)


def feature_spec(name):
    spec = {"model": name, "inputs": {k: list(v) for k, v in input_shapes(name).items()}}
    if name == "RRSTATS":
        spec.update(columns=["mean_rr_ms", "sdnn_ms"], intervals="all detected",
                    standardize="BWH train ECGs", ddof=1, epsilon=1e-8)
    if name in RR9_MODELS:
        spec.update(columns=["mean_rr_ms", "sdnn_ms"], source=RR, first_intervals=N_RR,
                    padding="exclude zero RR durations, preserve cached beat zeros",
                    order="mean RR and sample SD, then beat-major ECG when present",
                    standardize="two RR columns only, BWH train ECGs", ddof=1, epsilon=1e-8)
    elif name.startswith("LR-"):
        spec.update(order="RR seconds followed by beat-major cached R-to-R samples, when present",
                    padding="trailing zeros", standardize=False)
    if name.startswith("TINYAF-"):
        spec.update(rr_mean=RR_MEAN, rr_std=RR_STD, epsilon=1e-8)
    return spec


def environment(devices):
    info = {}
    for device in devices:
        if torch.device(device).type == "cuda":
            p = torch.cuda.get_device_properties(device)
            info[device] = dict(name=p.name, uuid=str(p.uuid), capability=[p.major, p.minor])
        else:
            info[device] = dict(name=platform.machine())
    return dict(python=platform.python_version(), devices=info,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                cublas=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
                packages={k: version(k) for k in ("numpy", "scipy", "pandas", "scikit-learn",
                                                  "pyarrow", "torch", "matplotlib")})


def source_hashes(files):
    return {str(p.relative_to(REPO)): sha256(p) for p in sorted(files)}


def training_sources():
    files = [REPO / f for f in ("scripts/train.py", "scripts/summarize.py",
                                "src/datasets/private/common.py", "src/datasets/private/waveform_shards.py")]
    for root in ("python_model", "src/training"):
        files.extend((REPO / root).rglob("*.py"))
    return source_hashes(files)


def prepare(out, config, audit, devices, limits, resume):
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifest = dict(config=config, config_sha256=config_hash, limits=limits,
                    input=audit, environment=environment(devices),
                    code=training_sources(),
                    features={k: feature_spec(k) for k in config["models"]},
                    training=dict(dtype="float32", deterministic=True, tf32=False, workers=0,
                                  fused_capturable_adam_on_cuda=config.get("cuda_graph", False),
                                  loss="unweighted BCEWithLogitsLoss", l2="Adam, all parameters",
                                  sampler="torch.randperm over all ECGs, keep partial batch",
                                  seeds="reset Python, NumPy, torch CPU and CUDA and sampler per run",
                                  retain="strict minimum validation BCE",
                                  selection="highest retained AP, lowest BCE, then grid order"))
    path = out / "manifest.json"
    if resume:
        saved = read(path)
        if manifest != {k: v for k, v in saved.items() if k != "revision"}:
            raise ValueError("Cannot resume with changed inputs, protocol, code or devices")
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
        manifest["revision"] = git.stdout.strip() or None
        write_json(path, manifest)
    return sha256(path)
