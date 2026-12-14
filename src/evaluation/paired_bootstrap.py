"""Paired patient draws for ECG-level discrimination and classification metrics."""

from itertools import combinations

import numpy as np
import torch


METRICS = ("auprc", "auroc", "sensitivity", "specificity", "ppv", "npv")


class Ranked:
    """Pre-sort once. Cumulative counts at the end of each tie handle repeated scores."""

    def __init__(self, patient_index, y, probabilities, threshold, device):
        order = np.argsort(-probabilities, kind="stable")
        scores = probabilities[order]
        ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
        self.endpoints = torch.as_tensor(ends, device=device)
        self.patients = torch.as_tensor(patient_index[order], device=device)
        self.positive = torch.as_tensor(y[order], dtype=torch.bool, device=device)
        self.cut = int((scores[ends] >= threshold).sum())

    def metrics(self, multiplicities):
        """Use integer counts up to the final ratios. Undefined ratios yield NaN."""
        weights = multiplicities.index_select(0, self.patients)
        tp = torch.cumsum(weights * self.positive, 0).index_select(0, self.endpoints)
        fp = torch.cumsum(weights * ~self.positive, 0).index_select(0, self.endpoints)
        zero = tp.new_zeros(1)
        tp, fp = torch.cat((zero, tp)).double(), torch.cat((zero, fp)).double()
        positives, negatives = tp[-1], fp[-1]
        # AP is the precision after each tie times the recall increment.
        precision = tp[1:] / (tp[1:] + fp[1:]).clamp_min(1)
        ap = (tp.diff() * precision).sum() / positives
        ap = torch.where(negatives > 0, ap, torch.nan)
        # Trapezoids award half credit for equal positive and negative scores.
        auc = (fp.diff() * (tp[1:] + tp[:-1])).sum() / (2 * positives * negatives)
        hit, false_alarm = tp[self.cut], fp[self.cut]
        tn, fn = negatives - false_alarm, positives - hit
        return torch.stack([ap, auc, hit / positives, tn / negatives,
                            hit / (hit + false_alarm), tn / (tn + fn)])


def pairs(groups, models):
    for label, group in groups.items():
        if len(group) < 2 or len(group) != len(set(group)) or not set(group) <= set(models):
            raise ValueError(f"Invalid model comparison group {label}")
        for a, b in combinations(group, 2):
            yield label, a, b


def check_settings(settings):
    if (settings["unit"] != "empi" or settings["method"] != "percentile"
            or not 0 < settings["confidence_level"] < 1 or settings["replicates"] < 1):
        raise ValueError("Expected a patient bootstrap with positive replicates and percentile CIs")


@torch.inference_mode()
def bootstrap(patients, y, probabilities, points, settings, device):
    """Return draws in [replicate, model, metric] order, sharing one draw across all models."""
    check_settings(settings)
    ids, index = np.unique(patients, return_inverse=True)
    n = len(ids)
    if not n or len(patients) != len(y) or set(probabilities) != set(points):
        raise ValueError("Invalid paired cohort")
    ranked = []
    ones = torch.ones(n, dtype=torch.int64, device=device)
    for name, p in probabilities.items():
        if len(y) != len(p) or not np.isfinite(p).all():
            raise ValueError("Incomplete predictions")
        prepared = Ranked(index, y, p, points[name]["threshold"], device)
        expected = np.array([points[name][key] for key in METRICS], dtype=float)
        computed = prepared.metrics(ones).cpu().numpy()
        if not np.allclose(computed, expected, rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f"{name} weighted estimator disagrees with direct metrics")
        ranked.append(prepared)
    rng = np.random.default_rng(settings["seed"])
    draws = torch.empty((settings["replicates"], len(ranked), len(METRICS)),
                        dtype=torch.float64, device=device)
    for i in range(len(draws)):
        sample = rng.integers(0, n, size=n)
        counts = torch.as_tensor(np.bincount(sample, minlength=n), device=device)
        draws[i] = torch.stack([r.metrics(counts) for r in ranked])
        if (i + 1) % 250 == 0:
            print(f"  {i + 1} / {len(draws)} paired draws", flush=True)
    return draws.cpu().numpy()


def interval(values, confidence):
    valid = values[np.isfinite(values)]
    tail = (1 - confidence) / 2
    low, high = np.quantile(valid, [tail, 1 - tail]).tolist() if len(valid) else (None, None)
    return dict(lower=low, upper=high, valid_draws=len(valid))


def summarize(cohort, points, draws, groups, confidence):
    """Percentile intervals for individual estimates and within-draw differences."""
    names = list(points)
    rows, differences = [], []
    for i, (name, point) in enumerate(points.items()):
        row = dict(cohort=cohort, model=name, **point)
        for j, metric in enumerate(METRICS):
            ci = interval(draws[:, i, j], confidence)
            row.update({metric + "_" + k: v for k, v in ci.items()})
        rows.append(row)
    for group, a, b in pairs(groups, names):
        delta = draws[:, names.index(a)] - draws[:, names.index(b)]
        for j, metric in enumerate(METRICS):
            left, right = points[a][metric], points[b][metric]
            diff = None if left is None or right is None else left - right
            differences.append(dict(cohort=cohort, group=group, model_a=a, model_b=b,
                                    metric=metric, difference=diff, **interval(delta[:, j], confidence)))
    return rows, differences
