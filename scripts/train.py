"""Train on BWH, select on BWH validation and freeze an evaluation configuration."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
import resource
from time import perf_counter

import torch

from python_model.runtime import configure_reference
from src.datasets.private.common import REPO, write_json
from src.training import artifacts, curves, data, engine, selection


def worker(out, names, config, audit, limits, device, manifest_hash):
    configure_reference()
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.cuda.set_device(device)
    start = perf_counter()
    train, val = data.development(Path(audit["root"]), names, limits=limits, counts=audit["counts"])
    elapsed = perf_counter() - start
    print(f"{device} loaded {names} train={len(train)} validation={len(val)} in {elapsed:.1f}s", flush=True)
    results = {}
    for name in names:
        configs = engine.grid(config)
        for params in configs:
            run_id = params["id"]
            engine.fit(out / "runs" / name / run_id, name, params, config,
                       train, val, device, manifest_hash)
            curves.render(out, name, config, run_id=run_id)
        results[name] = selection.select_model(out, name, config, val, device)
        chosen = results[name]["run"]["config"]["id"]
        curves.render(out, name, config, selected=chosen, run_id="")
        print(f"{device} selected {name} {chosen}", flush=True)
    stats = dict(models=names, device=device, load_seconds=elapsed, train=len(train), validation=len(val),
                 peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                 peak_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20 if gpu else 0)
    write_json(out / f"resources-{device.replace(':', '-')}.json", stats)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs/experiments/mgb_logreg.json")
    parser.add_argument("--out", type=Path, required=True, help="New private experiment directory")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="Small development subset, disable test config")
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--curves-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    if args.curves_only:
        config = artifacts.read(out / "manifest.json")["config"]
        path = out / "selection.json"
        selections = artifacts.read(path)["models"] if path.exists() else {}
        for name in config["models"]:
            selected = selections[name]["run"]["config"]["id"] if name in selections else None
            curves.render(out, name, config, selected)
        return
    configure_reference()
    config = artifacts.read(args.config)
    if (config["development"] != data.DEVELOPMENT or config["target"] != data.TARGET
            or config["optimizer"]["name"] != "Adam"):
        parser.error("Only BWH development, AF_OR_AFL and Adam are supported")
    names, devices = config["models"], args.devices
    if (not names or len(names) != len(set(names)) or len(devices) != len(set(devices))
            or len(devices) > len(names) or not engine.grid(config)
            or len({p["id"] for p in engine.grid(config)}) != len(engine.grid(config))):
        parser.error("Require distinct models, devices and grid entries, with at least one model per device")
    root = Path(artifacts.read(REPO / "config.json")["mgb"]["output_root"])
    if out.is_relative_to(root.resolve()):
        parser.error("Choose an experiment directory outside the dataset")
    limits = None
    if args.smoke:
        config.update(learning_rates=[config["learning_rates"][0]], l2=[config["l2"][0]], max_epochs=2)
        limits = {"train": 32768, "validation": 8192}
    if args.resume and (out / "selection.json").exists():
        parser.error("Selection already frozen. Use --curves-only or the evaluation command")
    audit = data.audit(root, "bwh")
    digest = artifacts.prepare(out, config, audit, devices, limits, args.resume)
    print(artifacts.environment(devices)["devices"], flush=True)
    jobs = [(out, names[i::len(devices)], config, audit, limits, device, digest)
            for i, device in enumerate(devices)]
    if len(jobs) == 1:
        results = worker(*jobs[0])
    else:
        results = {}
        with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(worker, *job) for job in jobs]
            for future in futures:
                results.update(future.result())
    if limits:
        write_json(out / "smoke.json", results)
    else:
        selection.freeze(out, config, results)
        print(f"Frozen selection in {out}", flush=True)


if __name__ == "__main__":
    main()
