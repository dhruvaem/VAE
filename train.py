"""Config-driven VAE experiments.

Experiments live in config/<model>.yaml (one file per model module). Run all
configs with `python train.py`, or specific ones with repeated `--config`.
"""

import argparse, csv, json, math, urllib.request
from pathlib import Path

import numpy as np
import torch
import torchvision
import yaml
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from scipy.io import loadmat
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import MODELS
from protocols import Protocol
from evals import (
    evaluate,
    evaluate_elbo,
    ladder_metrics,
    plot_depth,
    plot_layer_kl,
    plot_layer_pca,
    plot_ll_compare,
)
from probes.figures import make_figures, plot_history

ROOT = Path.cwd()
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FREYFACE_URL = (
    "https://raw.githubusercontent.com/MaximeVandegar/"
    "Papers-in-100-Lines-of-Code/main/Auto_Encoding_Variational_Bayes/"
    "Data/frey_rawface.mat"
)

# Keys consumed by train(), not passed to the model constructor.
TRAIN_KEYS = {
    "epochs",
    "bs",
    "lr",
    "seed",
    "limit_batches",
    "eval_every",
    "val_samples",
    "iw_samples",
}

# Schedule knobs consumed by Protocol (protocols.py)
PROTOCOL_KEYS = {
    "beta",
    "warmup_epochs",
    "binarize",
    "finetune_epochs",
    "finetune_every",
    "finetune_gamma",
    "finetune_mc",
}
# YAML lists become tuples so config.json signatures stay compatible with runs
# written before the move to YAML.
TUPLE_KEYS = {"enc_dims", "dec_dims", "latent_sizes", "hidden_sizes"}


# --- CONFIG


def load_experiments(path):
    exp = yaml.safe_load(Path(path).read_text())
    if "model" not in exp or "datasets" not in exp:
        raise ValueError(f"{path}: expected top-level 'model' and 'datasets'")
    exp.setdefault("group", exp["model"])  # output dir: runs/<group>/
    for spec in exp["datasets"].values():
        configs = [spec.get("base", {})] + list(spec.get("variants", {}).values())
        for cfg in configs:
            for key in TUPLE_KEYS:
                if key in cfg:
                    cfg[key] = tuple(cfg[key])
    return exp


# --- DATA

# Image shape per dataset, so --summary can build a model without loading data.
DATASET_SHAPES = {"mnist": (1, 28, 28), "freyface": (1, 28, 20)}


def _fetch(url, path):
    """Download url to path on first use; data/ is git-ignored."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"downloading {url} -> {path}")
        urllib.request.urlretrieve(url, path)
    return path


def load_data(name, seed=0):
    DATA.mkdir(parents=True, exist_ok=True)
    if name == "mnist":
        tf = transforms.ToTensor()
        tr = torchvision.datasets.MNIST(
            str(DATA / "MNIST"), train=True, transform=tf, download=True
        )
        va = torchvision.datasets.MNIST(
            str(DATA / "MNIST"), train=False, transform=tf, download=True
        )
        Xtr = torch.stack([x for x, _ in tr])
        Xva = torch.stack([x for x, _ in va])
    else:
        ff_path = _fetch(FREYFACE_URL, DATA / "FreyFace" / "frey_rawface.mat")
        ff = torch.as_tensor(loadmat(ff_path)["ff"], dtype=torch.float32)
        if ff.shape[0] != 1965:
            ff = ff.T
        X = (ff / 255.0).view(-1, 1, 28, 20)
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
        cut = int(0.9 * len(X))
        Xtr, Xva = X[perm[:cut]], X[perm[cut:]]

    return Xtr, Xva, tuple(Xtr.shape[1:])


def load_labels(name):
    if name != "mnist":
        return None
    ds = torchvision.datasets.MNIST(str(DATA / "MNIST"), train=False, download=True)
    return torch.as_tensor(ds.targets)


# --- TRAIN


def loader(X, bs, shuffle=False, drop_last=False):
    return DataLoader(
        TensorDataset(X),
        batch_size=bs,
        shuffle=shuffle,
        drop_last=drop_last,
        pin_memory=DEV.type == "cuda",
    )


def train(
    dataset,
    tag,
    model_name="vanilla",
    model_cfg=None,
    epochs=None,
    bs=128,
    lr=1e-3,
    seed=0,
    limit_batches=None,
    eval_every=1,
    val_samples=5,
    protocol=None,
    runs=None,
):
    protocol = protocol or Protocol()
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}; have {sorted(MODELS)}")
    runs = runs or RUNS
    torch.manual_seed(seed)
    if epochs is None:
        epochs = 20 if dataset == "mnist" else 200

    Xtr, Xva, image_shape = load_data(dataset, seed)
    model = MODELS[model_name](image_shape=image_shape, **(model_cfg or {})).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # BatchNorm1d needs >1 sample per batch; the rest of the pipeline is unaffected.
    drop_last = getattr(model, "batchnorm", False)

    out = runs / tag
    out.mkdir(parents=True, exist_ok=True)
    hist, last_val = [], float("nan")
    total = protocol.total_epochs(epochs)

    for ep in range(1, total + 1):
        plan = protocol.plan(ep, epochs)
        for group in opt.param_groups:
            group["lr"] = lr * plan.lr_scale
        Xep = protocol.prepare(Xtr)
        model.train()
        layer_sum, n = None, 0

        rec_sum = kl_sum = 0.0
        dim_sum = torch.zeros(model.latent_dim)
        for bi, (xb,) in enumerate(loader(Xep, bs, shuffle=True, drop_last=drop_last)):
            if limit_batches and bi >= limit_batches:
                break
            xb = xb.to(DEV)
            terms = model.loss_function(xb, plan.beta, num_samples=plan.num_samples)

            opt.zero_grad()
            terms["loss"].backward()
            opt.step()

            rec_sum += terms["recon"].item() * len(xb)
            kl_sum += terms["kl"].item() * len(xb)
            dim_sum += terms["kl_per_dim"].cpu() * len(xb)
            if "kl_per_layer" in terms:
                layer = terms["kl_per_layer"].cpu() * len(xb)
                layer_sum = layer if layer_sum is None else layer_sum + layer
            n += len(xb)

        if ep == 1 or ep % eval_every == 0 or ep == total:
            last_val = evaluate_elbo(model, Xva, samples=val_samples)["elbo"]
        row = dict(
            epoch=ep,
            recon=rec_sum / n,
            kl=kl_sum / n,
            val_elbo=last_val,
            kl_per_dim=(dim_sum / n).tolist(),
            active=int(((dim_sum / n) > 0.01).sum()),
        )
        if layer_sum is not None:
            row["kl_per_layer"] = (layer_sum / n).tolist()
        hist.append(row)
        phase = " ft" if ep > epochs else ""
        if ep in (1, 5) or ep % 10 == 0 or ep == total:
            print(
                f"{tag:28s} ep {ep:4d}/{total}{phase} rec {row['recon']:7.1f} "
                f"kl {row['kl']:6.1f} val {last_val:7.1f}"
            )
        if ep % 5 == 0 or ep == total:
            (out / "history.json").write_text(json.dumps(hist))

    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": model_name,
            "config": model.config(),
        },
        out / "model.pt",
    )
    return model, hist, Xva, out


# --- RUN


def run(model_name, dataset, tag, overrides, base, runs, smoke=False, epochs=None):
    cfg = {**base, **(overrides or {})}
    # A variant can request the first N rungs of the hierarchy, which is how the
    # paper's depth sweep (1..5 latent layers) is expressed in config.
    if "layers" in cfg:
        n = int(cfg.pop("layers"))
        assert 1 <= n <= len(cfg["latent_sizes"]), f"bad layers={n}"
        cfg["latent_sizes"] = cfg["latent_sizes"][:n]
        cfg["hidden_sizes"] = cfg["hidden_sizes"][:n]
    if epochs is not None:
        cfg["epochs"] = epochs
    if smoke:
        cfg.update(
            epochs=2,
            limit_batches=3,
            finetune_epochs=0,
            iw_samples=5,
        )
    name = f"{dataset}_{model_name}_{tag}"
    out = runs / name
    config_path = out / "config.json"
    # Resume only when the stored config matches this request. done.json alone
    # is not enough: changing epochs/lr/likelihood must retrain, not skip.
    signature = json.dumps(
        {"model": model_name, "dataset": dataset, **cfg},
        sort_keys=True,
        default=str,
    )
    if (
        (out / "done.json").exists()
        and config_path.exists()
        and config_path.read_text() == signature
    ):
        return json.loads((out / "done.json").read_text())
    if (out / "done.json").exists():
        print(f"  config changed for {name}; retraining")
    out.mkdir(parents=True, exist_ok=True)
    config_path.write_text(signature)

    model_cfg = {k: v for k, v in cfg.items() if k not in TRAIN_KEYS | PROTOCOL_KEYS}
    train_cfg = {k: v for k, v in cfg.items() if k in TRAIN_KEYS}
    protocol = Protocol(**{k: v for k, v in cfg.items() if k in PROTOCOL_KEYS})
    iw_samples = train_cfg.pop("iw_samples", 100)
    model, hist, Xva, out = train(
        dataset,
        name,
        model_name=model_name,
        model_cfg=model_cfg,
        runs=runs,
        protocol=protocol,
        **train_cfg,
    )
    plot_history(hist, out)

    if getattr(model, "L", 0):
        metrics = ladder_metrics(model, Xva, iw_samples=iw_samples)
        plot_layer_pca(model, Xva, load_labels(dataset), out)
        if smoke:
            assert len(metrics["kl_per_layer"]) == model.L
            assert all(map(math.isfinite, metrics["kl_per_layer"] + [metrics["iw_ll"]]))
    else:
        make_figures(model, Xva, out)
        metrics = evaluate(model, Xva)
        if smoke:
            assert math.isfinite(float(metrics["val_elbo"]))
    (out / "metrics.json").write_text(json.dumps(metrics))
    if "kl_per_layer" in metrics:
        print("  kl/layer", np.round(np.array(metrics["kl_per_layer"]), 2))

    # cfg holds the requested knobs; model.config() fills in resolved defaults
    # (capacity, image_shape), so the summary stops showing blanks.
    row = dict(name=name, model=model_name, dataset=dataset)
    for k, v in {**cfg, **model.config()}.items():
        row[k] = json.dumps(v) if isinstance(v, (tuple, list)) else v
    row.update(
        {k: json.dumps(v) if isinstance(v, list) else v for k, v in metrics.items()}
    )
    (out / "done.json").write_text(json.dumps(row))
    return row


def write_summary(run_rows, runs):
    runs.mkdir(parents=True, exist_ok=True)
    by_name = {}
    for path in runs.glob("*/done.json"):
        by_name[path.parent.name] = json.loads(path.read_text())
    for row in run_rows:
        by_name[row["name"]] = row

    merged = [by_name[name] for name in sorted(by_name)]

    fields = list(dict.fromkeys(k for r in merged for k in r))
    tmp = runs / "summary.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(merged)
    tmp.replace(runs / "summary.csv")

    # R^2 is comparable across datasets and likelihoods; raw ELBO nats are not.
    plottable = [r for r in merged if "r2" in r]
    if plottable:
        datasets = sorted({r["dataset"] for r in plottable})
        fig, axs = plt.subplots(
            1,
            len(datasets),
            figsize=(max(6, 0.45 * len(plottable) * max(len(datasets), 1)), 4),
            squeeze=False,
        )
        for ax, ds in zip(axs[0], datasets):
            rs = sorted(
                [r for r in plottable if r["dataset"] == ds], key=lambda r: r["name"]
            )
            ax.bar(range(len(rs)), [float(r["r2"]) for r in rs], color="steelblue")
            ax.set_xticks(range(len(rs)))
            ax.set_xticklabels(
                [r["name"][len(ds) + 1 :] for r in rs],
                rotation=60,
                ha="right",
                fontsize=7,
            )
            ax.set_title(f"{ds}: recon R^2 (higher is better)")
            ax.axhline(0, color="k", lw=0.6)
        fig.tight_layout()
        fig.savefig(runs / "summary.png", dpi=120)
        plt.close(fig)

    plot_ll_compare(merged, runs)
    plot_layer_kl(merged, runs)
    plot_depth(merged, runs)
    return merged


# --- SUMMARY


def summarize(model_name, dataset, cfg, tag="base"):
    """Print a model's architecture, per-layer output shapes, and parameter counts."""
    model_cfg = {k: v for k, v in cfg.items() if k not in TRAIN_KEYS | PROTOCOL_KEYS}
    try:
        shape = DATASET_SHAPES[dataset]
    except KeyError:
        raise SystemExit(
            f"--summary: unknown dataset {dataset!r}; add it to DATASET_SHAPES"
        )
    model = MODELS[model_name](image_shape=shape, **model_cfg).eval()

    # Record each leaf module's output shape on one encode/decode pass.
    rows, handles = {}, []
    for name, module in model.named_modules():
        if list(module.children()):
            continue

        def capture(module, inputs, output, name=name):
            if isinstance(output, torch.Tensor) and isinstance(inputs[0], torch.Tensor):
                rows.setdefault(
                    name,
                    (
                        type(module).__name__,
                        tuple(inputs[0].shape),
                        tuple(output.shape),
                        sum(p.numel() for p in module.parameters(recurse=False)),
                    ),
                )

        handles.append(module.register_forward_hook(capture))
    try:
        with torch.no_grad():
            dummy = torch.zeros(2, *shape)
            mu, _ = model.encode(dummy)
            rec = model.decode_image(mu)
    finally:
        for handle in handles:
            handle.remove()

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== {dataset} / {model_name} / {tag} ===")
    print(f"config:  {model.config()}")
    print(f"params:  {total:,} ({trainable:,} trainable)")
    if getattr(model, "L", 0):
        print(f"rungs:   L={model.L}, latent_dim={model.latent_dim}")
    print(
        f"\n{'module':26s} {'type':15s} {'input':>16s} "
        f"{'output':>16s} {'params':>10s}"
    )
    for name, (kind, in_shape, out_shape, count) in rows.items():
        print(
            f"{name:26s} {kind:15s} {str(in_shape):>16s} "
            f"{str(out_shape):>16s} {count:10,d}"
        )
    print(
        f"\nx {tuple(dummy.shape)} -> encode {tuple(mu.shape)} "
        f"-> decode {tuple(rec.shape)}"
    )


# --- CLI


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        action="append",
        metavar="PATH",
        help="YAML experiment config (repeatable); default: all config/*.yaml",
    )
    ap.add_argument("--out", metavar="DIR", help="run root (default runs)")
    ap.add_argument("--epochs", type=int, help="override epochs for every run")
    ap.add_argument("--smoke", action="store_true", help="tiny run for wiring checks")
    ap.add_argument(
        "--summary",
        action="store_true",
        help="print each config's base model architecture and exit (no training)",
    )
    args = ap.parse_args()

    paths = (
        [Path(p) for p in args.config] if args.config else sorted(CONFIG.glob("*.yaml"))
    )
    if args.summary:
        for path in paths:
            exp = load_experiments(path)
            for dataset, spec in exp["datasets"].items():
                summarize(exp["model"], dataset, spec.get("base", {}))
        return

    root = Path(args.out or ("runs_smoke" if args.smoke else RUNS))
    root.mkdir(parents=True, exist_ok=True)
    # Configs sharing a `group` write into the same runs/<group>/ and summary.
    groups = {}
    for path in paths:
        exp = load_experiments(path)
        rows = groups.setdefault(exp["group"], [])
        for dataset, spec in exp["datasets"].items():
            base = spec.get("base", {})
            for tag, overrides in spec.get("variants", {}).items():
                rows.append(
                    run(
                        exp["model"],
                        dataset,
                        tag,
                        overrides,
                        base,
                        root / exp["group"],
                        args.smoke,
                        args.epochs,
                    )
                )
    rows = []
    for group, group_rows in groups.items():
        rows.extend(write_summary(group_rows, root / group))

    print(
        f"\n{'run':34s} {'recon':>8s} {'kl':>7s} {'ELBO':>8s} {'-IW LL':>8s} {'active':>6s}"
    )
    for r in rows:
        iw = r.get("iw_ll")
        iw_s = f"{-float(iw):8.2f}" if isinstance(iw, (int, float)) else f"{'':>8s}"
        print(
            f"{r['name']:34s} {r['recon']:8.1f} {r['kl']:7.1f} "
            f"{r['val_elbo']:8.1f} {iw_s} {r['active_dims']:6d}"
        )


if __name__ == "__main__":
    main()
