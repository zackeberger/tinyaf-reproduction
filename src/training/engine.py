"""One shuffled training epoch, fixed-weight scoring and resumable Adam runs."""

from copy import deepcopy
from itertools import product
import math
import random
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch
from torch import nn

from python_model.features import STATS_INPUTS
from python_model.runtime import build_model, load_checkpoint
from scripts.summarize import metrics
from src.datasets.private.common import sha256, write_json
from .artifacts import atomic_save, read, save_table


def grid(config):
    return [dict(id=f"lr-{lr:g}_l2-{l2:g}", lr=lr, l2=l2)
            for lr, l2 in product(config["learning_rates"], config["l2"])]


def initialize(name, train, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed)
    model = build_model(name)
    if name in STATS_INPUTS:
        sd, mean = torch.std_mean(train.features[STATS_INPUTS[name]].double(), dim=0, correction=1)
        if not torch.isfinite(sd).all() or (sd <= 0).any():
            raise ValueError("Invalid BWH training feature scales")
        model.hr_mean.copy_(mean)
        model.hr_std.copy_(sd)
    return model.to(device), sampler


class TrainStep:
    """Optionally replay the same PyTorch step for fixed-size CUDA batches."""

    def __init__(self, model, optimizer, device, size, capture=False):
        self.model, self.optimizer = model, optimizer
        self.device, self.size = device, size
        self.criterion = nn.BCEWithLogitsLoss()
        self.total = torch.zeros((), dtype=torch.float64, device=device)
        self.warmup = 3 if capture else None
        self.graph = None

    def update(self, args, y):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.criterion(self.model(*args).view_as(y), y)
        loss.backward()
        self.optimizer.step()
        self.total.add_(loss.detach().double() * len(y))

    def __call__(self, args, y):
        if self.warmup != 0 or len(y) != self.size:
            self.update(tuple(x.to(self.device, non_blocking=True) for x in args),
                        y.to(self.device, non_blocking=True))
            if self.warmup:
                self.warmup -= 1
            return
        if self.graph is None:
            self.inputs = tuple(torch.empty_like(x, device=self.device) for x in args)
            self.target = torch.empty_like(y, device=self.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.update(self.inputs, self.target)
        for x, dst in zip(args, self.inputs):
            dst.copy_(x, non_blocking=True)
        self.target.copy_(y, non_blocking=True)
        self.graph.replay()


def epoch(step, train, name, generator):
    step.model.train()
    step.total.zero_()
    for rows in torch.randperm(len(train), generator=generator).split(step.size):
        step(*train.batch(name, rows, "cpu"))
    return step.total.item() / len(train)


@torch.inference_mode()
def predict(model, data, name, device, size):
    model.eval()
    result = []
    for start in range(0, len(data), size):
        args, _ = data.batch(name, slice(start, start + size), device)
        result.append(model(*args).reshape(-1))
    logits = torch.cat(result).cpu().numpy()
    if len(logits) != len(data) or not np.isfinite(logits).all():
        raise ValueError("Missing or non-finite logits")
    return logits


def probabilities(logits):
    return expit(logits.astype(np.float64))


def continuous(y, logits):
    loss = nn.BCEWithLogitsLoss(reduction="none")(
        torch.from_numpy(logits), torch.as_tensor(y, dtype=torch.float32))
    return dict(bce=loss.double().mean().item(), **metrics(y, probabilities(logits)))


def validation(model, data, name, device, size):
    logits = predict(model, data, name, device, size)
    scores = continuous(data.target.numpy().ravel(), logits)
    if scores["auprc"] is None:
        raise ValueError("Validation requires both classes")
    return scores


def rng_state(generator, device):
    # Store NumPy's uint32 array as a tensor for weights_only loading.
    alg, keys, pos, gaussian, cached = np.random.get_state()
    return dict(sampler=generator.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
                python=random.getstate(), numpy=(alg, torch.from_numpy(keys), pos, gaussian, cached))


def restore_rng(state, generator, device):
    generator.set_state(state["sampler"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    random.setstate(state["python"])
    alg, keys, *rest = state["numpy"]
    np.random.set_state((alg, keys.numpy(), *rest))


def fit(directory, name, params, config, train, val, device, manifest_hash):
    directory.mkdir(parents=True, exist_ok=True)
    best, last = directory / "best.pt", directory / "last.pt"
    history, result = directory / "history.csv", directory / "result.json"
    run = dict(model=name, config=params, manifest_sha256=manifest_hash, device=device)
    if result.exists():
        record = read(result)
        if (record["run"] != run or record["status"] != "complete"
                or sha256(best) != record["sha256"] or sha256(history) != record["history_sha256"]):
            raise ValueError(f"Invalid completed run {directory}")
        return record
    model, sampler = initialize(name, train, config["seed"], device)
    opt = config["optimizer"]
    capture = config.get("cuda_graph", False) and torch.device(device).type == "cuda"
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["l2"],
                                 betas=tuple(opt["betas"]), eps=opt["eps"],
                                 fused=capture, capturable=capture)
    size = config["batch_size"]
    step = TrainStep(model, optimizer, device, size, capture)
    rows, best_epoch, best_loss, best_weights = [], 0, math.inf, None
    if last.exists():
        state = torch.load(last, weights_only=True, map_location="cpu")
        if state["run"] != run:
            raise ValueError(f"Resume mismatch at {last}")
        rows = state["history"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], sampler, device)
        best_epoch, best_loss = state["best_epoch"], state["best_loss"]
        best_weights = state["best_weights"]
        save_table(history, rows)
        atomic_save(best, best_weights)

    while len(rows) < config["max_epochs"] and len(rows) - best_epoch < config["patience"]:
        start = perf_counter()
        number = len(rows) + 1
        loss = epoch(step, train, name, sampler)
        v = validation(model, val, name, device, size)
        if not math.isfinite(loss) or not math.isfinite(v["bce"]):
            raise ValueError("Non-finite BCE")
        improved = v["bce"] < best_loss
        if improved:
            best_loss, best_epoch = v["bce"], number
            best_weights = deepcopy(model.state_dict())
        seconds = perf_counter() - start
        rows.append(dict(epoch=number, train_bce=loss, val_bce=v["bce"], val_auprc=v["auprc"],
                         val_auroc=v["auroc"], seconds=seconds, improved=improved))
        # last.pt is authoritative, even if the job exits before writing the CSV or best.pt.
        atomic_save(last, dict(run=run, epoch=number, history=rows, model=model.state_dict(),
                               optimizer=optimizer.state_dict(), rng=rng_state(sampler, device),
                               best_weights=best_weights, best_epoch=best_epoch,
                               best_loss=best_loss, stale=number - best_epoch))
        save_table(history, rows)
        if improved:
            atomic_save(best, best_weights)
        if number == 1 or number % 5 == 0:
            print(f"{device} {name} {params['id']} epoch {number} ({seconds:.2f}s) "
                  f"BCE {loss:.6f}/{v['bce']:.6f} AP {v['auprc']:.6f} best {best_epoch}", flush=True)

    retained = load_checkpoint(name, best, device)
    scores = validation(retained, val, name, device, size)
    if any(rows[best_epoch - 1]["val_" + k] != v for k, v in scores.items()):
        raise ValueError("Retained checkpoint failed validation replay")
    record = dict(run=run, status="complete", epochs=len(rows), best_epoch=best_epoch,
                  validation=scores, sha256=sha256(best), history_sha256=sha256(history),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    write_json(result, record)
    print(f"Finished {name} {params['id']} at {len(rows)}, retained {best_epoch}", flush=True)
    return record
