"""Input contracts for the saved MGB arrays and the raw-window runtime."""

import torch

RR = "beat_rr_seconds"
N_RR, N_ECG, WIDTH = 9, 8, 100
RR9_STATS = "rrstats9"
RR9_MODELS = ("RRSTATS-9", "LR-RRSTATS-9-ECG")
STATS_INPUTS = {"RRSTATS": "rrstats", **dict.fromkeys(RR9_MODELS, RR9_STATS)}
LINEAR_WIDTHS = {"LR-RR": N_RR, "LR-ECG": N_ECG * WIDTH, "LR-RR-ECG": N_RR + N_ECG * WIDTH,
                 "RRSTATS-9": 2, "LR-RRSTATS-9-ECG": 2 + N_ECG * WIDTH}


def input_shapes(name):
    """Return ordered, unbatched shapes. RR values on disk are already in seconds."""
    if name in ("RRSTATS", "HRHRV"):
        return {"rrstats": (2,)}
    if name in ("SMALLNN", "LARGENN"):
        return {"trace": (1000,)}
    if name in ("TINYAF-S", "TINYAF-M", "TINYAF-L"):
        return {"beats": (20, WIDTH), RR: (20,)}
    if name not in LINEAR_WIDTHS:
        raise ValueError(f"Unknown model {name}")
    shapes = {}
    if name in RR9_MODELS:
        shapes[RR9_STATS] = (2,)
    elif name != "LR-ECG":
        shapes[RR] = (N_RR,)
    if name not in ("LR-RR", "RRSTATS-9"):
        shapes["beats"] = (N_ECG, WIDTH)
    return shapes


def rrstats9(rr):
    """Mean and sample SD in ms over the observed part of the LR-RR vector."""
    intervals = rr[:, :N_RR].double() * 1000
    observed = intervals != 0
    n = observed.sum(dim=1)
    if (n < 2).any() or (intervals < 0).any() or not torch.isfinite(intervals).all():
        raise ValueError("RRStats-9 requires at least two valid RR intervals")
    mean = intervals.sum(1) / n
    centered = (intervals - mean[:, None]).masked_fill(~observed, 0)
    sd = (centered.square().sum(1) / (n - 1)).sqrt()
    return torch.stack((mean, sd), dim=1).float()


def representation(name, beats=None, rr=None, stats9=None):
    """Build a batch of linear features without changing the stored zero padding."""
    if name == "LR-RR":
        return rr[:, :N_RR].contiguous()
    if name == "LR-ECG":
        return beats[:, :N_ECG].flatten(1).contiguous()
    if name == "LR-RR-ECG":
        return torch.cat((representation("LR-RR", rr=rr),
                          representation("LR-ECG", beats=beats)), dim=1)
    if name in RR9_MODELS:
        stats = rrstats9(rr) if stats9 is None else stats9
        if name == "RRSTATS-9":
            return stats
        return torch.cat((stats, representation("LR-ECG", beats=beats)), dim=1)
    raise ValueError(f"Unknown representation {name}")
