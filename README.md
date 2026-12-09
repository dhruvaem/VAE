# VAE experiments

Config-driven VAE experiments on MNIST and FreyFace: a conv VanillaVAE, a
hierarchical MLP VAE, and the paper's Ladder VAE (Sønderby et al., 2016), plus
three investigation probes that test what the ELBO does *not* measure: the
diagonal posterior family, prior holes in the aggregate posterior, and OOD
ranking.

## Setup

Python 3.12. From the repo root:

```bash
source .venv/bin/activate          # or: python -m venv .venv && source .venv/bin/activate
pip install torch torchvision scipy matplotlib pyyaml
```

CUDA is used when available. All paths are relative to the directory you run
from, so run everything from the repo root.

## Train

Experiments live in `config/<model>.yaml`, one file per model module. The file
declares the registry name, per-dataset base configs, and the variant grid:

```yaml
group: LVAE            # runs live under runs/LVAE/
model: lvae
datasets:
  mnist:
    base: {latent_sizes: [64, 32, 16, 8, 4], epochs: 2000, ...}
    variants:
      lvae_bn_wu: {}
```

```bash
python train.py                                        # all config/*.yaml
python train.py --config config/vae.yaml               # one model's sweep
python train.py --config config/vae.yaml --config config/lvae.yaml
python train.py --config config/lvae.yaml --smoke      # 2 epochs, 3 batches
python train.py --config config/lvae.yaml --summary    # architecture, shapes, params (no training)
python train.py --config config/vae.yaml --config config/lvae.yaml --epochs 400
```

Each run writes to `runs/<group>/<dataset>_<model>_<tag>/` with
`model.pt`, `config.json`, `history.json`, `metrics.json`, and figures, then
`train.py` rebuilds that group's `summary.csv` / `summary.png`. Configs sharing
a `group` share a directory and summary. A run is skipped only when its stored
config matches the request, so changing a knob retrains it. Use `--out DIR` to
replace the run root (`--smoke` defaults to `runs_smoke/`) and
`--epochs N` to override the epoch budget for every run.

| config | group | model | contents |
|---|---|---|---|
| `config/vanilla_vae.yaml` | `vanilla` | `vanilla` | conv VAE grid: latent dim, β, prior, likelihood, seeds |
| `config/vae.yaml` | `LVAE` | `vae` | paper VAE: `vae`, `vae_bn`, `vae_bn_wu` |
| `config/lvae.yaml` | `LVAE` | `lvae` | paper Ladder VAE: `lvae_bn_wu` |

Loop knobs (any config): `epochs`, `bs`, `lr`, `seed`, `limit_batches`,
`eval_every`, `val_samples`, `iw_samples` (test bound), and `layers` (use the
first N rungs of `latent_sizes` / `hidden_sizes`, for depth sweeps).

The training schedule is separate. `beta`, `warmup_epochs` (linear KL ramp, paper
N_t = 200), `binarize` (per-epoch Bernoulli resampling of the training images),
and `finetune_epochs` / `finetune_every` / `finetune_gamma` / `finetune_mc` are
the Ladder-VAE paper protocol implemented in `protocols.Protocol`. `train()` is
model-agnostic: it needs `model.loss_function(x, beta, num_samples)` and a
`Protocol`, so another model family is trained by pairing it with its own
protocol.

## Ladder VAE experiments

`models/vae.py` is the paper's hierarchical MLP VAE (`vae`); `models/lvae.py`
adds the top-down inference stack and precision merge (`lvae`). Both use
layer-wise Gaussians, leaky rectifiers, and a Bernoulli output. Hierarchical
runs report:

- `-ELBO` and `-IW LL` (importance-weighted bound, Eq. 12) in nats, lower is
  better, plotted in `compare_ll.png`;
- mean KL per layer and active units (`KL > 0.01`, paper Table 2), plotted in
  `compare_layers.png` and `kl_layers.png`;
- PCA of one posterior draw per layer, colored by digit (`pca_layers.png`,
  paper Fig. 7).

Paper comparison on MNIST:

```bash
python train.py --config config/vae.yaml --config config/lvae.yaml
```

### Depth sweep (paper Fig. 3)

The `L1`..`L4` variants in `config/vae.yaml` and `config/lvae.yaml` train the
first N rungs of the hierarchy; the un-suffixed runs are the 5-layer points.
After they finish, `train.py` writes `figure3.png` into that group's run
directory as part of the summary (skipped until at least two depths are
present).

Panels: train L1 at the last epoch, test L1, and the test IW bound (the sample
count follows the run's `iw_samples`; the paper uses 5000).

## Probes

```bash
python -m probes.posterior_gap        # family limit: KL = ln(modes) + shape (2-D toy, no checkpoint)
python -m probes.prior_holes          # aggregate-posterior holes on the 2-D MNIST run
python -m probes.ood_probe            # ID vs OOD likelihood ranking on the MNIST baseline
```

`probes/prior_holes.py` and `probes/ood_probe.py` take an optional run directory (defaults:
`runs/vanilla/mnist_vanilla_latent_2` and
`runs/vanilla/mnist_vanilla_baseline`, both produced by
`config/vanilla_vae.yaml`). Each prints its metrics and writes a figure under
`investigate/`.

## Data

MNIST and FashionMNIST download on first use into `data/` (torchvision), and
FreyFace is fetched from a public mirror into `data/FreyFace/frey_rawface.mat`
when absent. `data/`, `runs*/`, and `investigate/` (probe figures) are created
as needed and git-ignored.

## Layout

| path | contents |
|---|---|
| `train.py` | config loader, grid runner, data loading, checkpoints, summary |
| `config/` | one YAML experiment file per model |
| `protocols.py` | per-epoch training policy: beta warm-up, binarization, fine-tuning |
| `evals.py` | ELBO / IW bound, aggregate posterior, reconstruction quality, ladder metrics, prior-hole / kNN / KDE metrics |
| `models/` | `BaseVAE`, `VanillaVAE`, `VAE`, `LadderVAE`, shared `gaussian` helpers, checkpoint loader |
| `probes/posterior_gap.py` | probe 1: diagonal-family KL floor on a multimodal toy |
| `probes/prior_holes.py` | probe 2: prior mass in aggregate-posterior holes |
| `probes/ood_probe.py` | probe 3: ELBO as an OOD detector, including degenerate inputs |
| `runs/`, `runs_smoke/` | generated runs: `runs/<group>/` (git-ignored) |
| `investigate/` | probe figures (git-ignored) |
