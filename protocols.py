#Per-epoch training policy, kept separate from the generic loop in train.py.

from typing import NamedTuple

import torch


class EpochPlan(NamedTuple):
    """Everything the training loop needs to know about the current epoch."""

    beta: float
    num_samples: int
    lr_scale: float


class Protocol:
    def __init__(
        self,
        beta=1.0,
        warmup_epochs=0,
        binarize=False,
        finetune_epochs=0,
        finetune_every=200,
        finetune_gamma=0.75,
        finetune_mc=10,
    ):
        self.beta = beta
        self.warmup_epochs = warmup_epochs
        self.binarize = binarize
        self.finetune_epochs = finetune_epochs
        self.finetune_every = finetune_every
        self.finetune_gamma = finetune_gamma
        self.finetune_mc = finetune_mc

    def total_epochs(self, epochs):
        """Base epochs plus the optional fine-tuning phase."""
        return epochs + self.finetune_epochs

    def plan(self, ep, epochs):
        """Objective weight, MC samples, and LR factor for epoch `ep`."""
        fine_tune = ep > epochs
        # Paper Eq. 22: beta ramps linearly over the first N_t epochs.
        ramp = min(1.0, ep / self.warmup_epochs) if self.warmup_epochs else 1.0
        lr_scale = (
            self.finetune_gamma ** ((ep - epochs - 1) // self.finetune_every)
            if fine_tune
            else 1.0
        )
        return EpochPlan(
            beta=self.beta * ramp,
            num_samples=self.finetune_mc if fine_tune else 1,
            lr_scale=lr_scale,
        )

    def prepare(self, X):
        """Per-epoch view of the training data (paper: resample binarized values)."""
        return torch.bernoulli(X) if self.binarize else X
