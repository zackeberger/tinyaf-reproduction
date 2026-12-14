"""Logistic regression on ordered RR durations and/or time-normalized ECG beats."""

import torch
from torch import nn

from ..features import LINEAR_WIDTHS, RR9_MODELS, representation


class LogisticRegression(nn.Module):
    input_kind = "beats"

    def __init__(self, name):
        super().__init__()
        self.name = name
        if name in RR9_MODELS:
            self.register_buffer("hr_mean", torch.zeros(2))
            self.register_buffer("hr_std", torch.ones(2))
        self.fc = nn.Linear(LINEAR_WIDTHS[name], 1)

    def forward(self, x, rr_seconds=None):
        # Raw-window inference supplies the full beat stack and RR vector.
        # Training can assemble just the requested columns before GPU transfer.
        if rr_seconds is not None:
            x = representation(self.name, x, rr_seconds)
        if x.ndim != 2 or x.shape[1] != self.fc.in_features:
            raise ValueError(f"Expected {self.fc.in_features} features for {self.name}")
        if self.name in RR9_MODELS:
            stats = (x[:, :2] - self.hr_mean) / (self.hr_std + 1e-8)
            x = stats if self.name == "RRSTATS-9" else torch.cat((stats, x[:, 2:]), dim=1)
        return self.fc(x)
