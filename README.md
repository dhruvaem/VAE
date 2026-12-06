# VAE experiments

Vanilla VAE (conv encoder/decoder) experiments on MNIST and FreyFace, plus three
investigation probes that test what the ELBO does *not* measure: the diagonal
posterior family, prior holes in the aggregate posterior, and OOD ranking.

## Setup

Python 3.12. From the repo root:

```bash
source .venv/bin/activate          # or: python -m venv .venv && source .venv/bin/activate
pip install torch torchvision scipy matplotlib
```

CUDA is used when available. All paths are relative to the directory you run
from, so run everything from the repo root.

## Train

```bash
python train.py
```

Runs the grid in `EXPERIMENTS` (`train.py`): dataset × latent dim × β × prior ×
likelihood × encoder/decoder width × seeds. Each run writes to
`investigate/runs_mlp/<dataset>_vanilla_<tag>/` with `model.pt`, `config.json`,
`history.json`, `metrics.json`, and figures, then `train.py` rebuilds
`investigate/runs_mlp/summary.csv` and `summary.png`.

The full grid is slow. To run less, trim `EXPERIMENTS`; a run is skipped only
when its stored config matches the request, so changing a knob retrains it.

## Probes

```bash
python posterior_gap.py        # family limit: KL = ln(modes) + shape (2-D toy, no checkpoint)
python prior_holes.py          # aggregate-posterior holes on the 2-D MNIST run
python ood_probe.py            # ID vs OOD likelihood ranking on the MNIST baseline
```

`prior_holes.py` and `ood_probe.py` take an optional run directory (defaults:
`investigate/runs_mlp/mnist_vanilla_latent_2` and
`investigate/runs_mlp/mnist_vanilla_baseline`). Each prints its metrics and
writes a figure under `investigate/`.

## Data

MNIST and FashionMNIST download on first use into `data/`; FreyFace must be
present at `data/FreyFace/frey_rawface.mat`. `data/` is git-ignored.

## Layout

| path | contents |
|---|---|
| `train.py` | grid runner, data loading, checkpoints, summary |
| `evals.py` | ELBO, aggregate posterior, reconstruction quality, prior-hole / kNN / KDE metrics |
| `models/` | `BaseVAE`, `VanillaVAE`, checkpoint loader |
| `posterior_gap.py` | probe 1: diagonal-family KL floor on a multimodal toy |
| `prior_holes.py` | probe 2: prior mass in aggregate-posterior holes |
| `ood_probe.py` | probe 3: ELBO as an OOD detector, including degenerate inputs |
| `investigate/` | generated runs (`runs_mlp/`) and probe figures (git-ignored) |
