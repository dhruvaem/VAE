# VAE experiments

Config-driven VAEs on MNIST and FreyFace: a conv VAE (`vanilla`), a hierarchical
MLP VAE (`vae`), and the Ladder VAE (Sønderby et al., 2016), plus three probes
that test what the ELBO does not measure.

## Setup

Python 3.12, from the repo root:

```bash
source .venv/bin/activate      # or: python -m venv .venv && source .venv/bin/activate
pip install torch torchvision scipy matplotlib pyyaml
```

CUDA is used when available; run everything from the repo root.

## Train

Experiments live in `config/<model>.yaml`: per-dataset `base` configs plus a
`variants` grid (`config/vanilla_vae.yaml`, `config/vae.yaml`, `config/lvae.yaml`).

```bash
python train.py                                     # every config and variant
python train.py --config config/vae.yaml            # one family's sweep
python train.py --config config/vae.yaml --config config/lvae.yaml
python train.py --config config/lvae.yaml --smoke   # 2 epochs, 3 batches
python train.py --config config/lvae.yaml --summary # architecture/shapes/params, no training
```

Runs land in `runs/<group>/<dataset>_<model>_<tag>/` (`model.pt`, `config.json`,
`history.json`, `metrics.json`, figures) and rebuild that group's `summary.csv` /
`summary.png`. A run is skipped when its stored config matches, so changing a
knob retrains it. `--out DIR` changes the root (`--smoke` uses `runs_smoke/`);
`--epochs N` overrides the budget.

Loop knobs: `epochs`, `bs`, `lr`, `seed`, `limit_batches`, `eval_every`,
`val_samples`, `iw_samples`, `layers` (first N rungs, for depth sweeps). The
schedule (`beta`, `warmup_epochs`, `binarize`, `finetune_*`) is the paper
protocol in `protocols.Protocol`.

## Models and figures

`vae` is the hierarchical bottom-up model; `lvae` adds top-down inference and a
precision merge. Hierarchical runs report `-ELBO` and `-IW LL` (`compare_ll.png`),
per-layer KL and active units (`compare_layers.png`, `kl_layers.png`), and
per-layer posterior PCA (`pca_layers.png`). The `L1`..`L4` variants train the
first N rungs; once two depths exist, `train.py` writes the paper's Fig. 3
comparison as `figure3.png`.

## Probes

```bash
python -m probes.posterior_gap   # KL floor of a diagonal Gaussian (toy, no checkpoint)
python -m probes.prior_holes     # prior mass in aggregate-posterior holes
python -m probes.ood_probe       # ELBO as an OOD detector
```

Each writes a figure to `investigate/`; the last two take an optional run
directory (defaults under `runs/vanilla/`).

## Data

MNIST/FashionMNIST download into `data/`; FreyFace is fetched on demand. `data/`,
`runs*/`, and `investigate/` are git-ignored.

## Layout

| path | contents |
|---|---|
| `train.py` | config loader, grid runner, training loop, checkpoints, summary |
| `config/` | one YAML experiment file per model |
| `protocols.py` | per-epoch training policy (beta ramp, binarization, fine-tuning) |
| `evals.py` | ELBO/IW bound, aggregate posterior, reconstruction, ladder metrics |
| `models/` | `BaseVAE`, `VanillaVAE`, `VAE`, `LadderVAE`, Gaussian helpers |
| `probes/` | the three probes |
| `runs*/`, `investigate/` | generated runs and probe figures (git-ignored) |
