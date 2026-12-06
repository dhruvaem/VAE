import csv, json, math
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from scipy.io import loadmat
import matplotlib.pyplot as plt

from models import MODELS
from evals import evaluate, evaluate_elbo, plot_prior_posterior

ROOT = Path.cwd()
RUNS = ROOT / "investigate" / "runs_mlp"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- DATA


def load_data(name, seed=0):
    if name == "mnist":
        tf = transforms.ToTensor()
        tr = torchvision.datasets.MNIST(
            str(ROOT / "data/MNIST"), train=True, transform=tf, download=True
        )
        va = torchvision.datasets.MNIST(
            str(ROOT / "data/MNIST"), train=False, transform=tf, download=True
        )
        Xtr = torch.stack([x for x, _ in tr])
        Xva = torch.stack([x for x, _ in va])
    else:
        ff = torch.as_tensor(
            loadmat(ROOT / "data/FreyFace/frey_rawface.mat")["ff"], dtype=torch.float32
        )
        if ff.shape[0] != 1965:
            ff = ff.T
        X = (ff / 255.0).view(-1, 1, 28, 20)
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
        cut = int(0.9 * len(X))
        Xtr, Xva = X[perm[:cut]], X[perm[cut:]]

    return Xtr, Xva, tuple(Xtr.shape[1:])


# --- TRAIN


def loader(X, bs, shuffle=False):
    return DataLoader(
        TensorDataset(X),
        batch_size=bs,
        shuffle=shuffle,
        pin_memory=DEV.type == "cuda",
    )


def train(
    dataset,
    tag,
    model_name="vanilla",
    epochs=None,
    bs=128,
    lr=1e-3,
    seed=0,
    beta=1.0,
    limit_batches=None,
    **cfg,
):
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}; have {sorted(MODELS)}")
    torch.manual_seed(seed)
    epochs = epochs or (20 if dataset == "mnist" else 200)

    Xtr, Xva, image_shape = load_data(dataset, seed)
    model = MODELS[model_name](image_shape=image_shape, **cfg).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    out = RUNS / tag
    out.mkdir(parents=True, exist_ok=True)
    hist = []

    for ep in range(1, epochs + 1):
        model.train()
        rec_sum = kl_sum = 0.0
        dim_sum, n = torch.zeros(model.latent_dim), 0
        for bi, (xb,) in enumerate(loader(Xtr, bs, shuffle=True)):
            if limit_batches and bi >= limit_batches:
                break
            xb = xb.to(DEV)
            terms = model.loss_function(xb, beta)

            opt.zero_grad()
            terms["loss"].backward()
            opt.step()

            rec_sum += terms["recon"].item() * len(xb)
            kl_sum += terms["kl"].item() * len(xb)
            dim_sum += terms["kl_per_dim"].cpu() * len(xb)
            n += len(xb)

        velbo = evaluate_elbo(model, Xva, samples=5)["elbo"]
        row = dict(
            epoch=ep,
            recon=rec_sum / n,
            kl=kl_sum / n,
            val_elbo=velbo,
            kl_per_dim=(dim_sum / n).tolist(),
            active=int(((dim_sum / n) > 0.01).sum()),
        )
        hist.append(row)
        if ep in (1, 5) or ep % 10 == 0 or ep == epochs:
            print(
                f"{tag:28s} ep {ep:3d}/{epochs} rec {row['recon']:7.1f} "
                f"kl {row['kl']:6.1f} val {velbo:7.1f}"
            )
        if ep % 5 == 0 or ep == epochs:
            (out / "history.json").write_text(json.dumps(hist))

    # Checkpoint so any run can be re-probed later (latent usage, holes, etc.).
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": model_name,
            "config": model.config(),
        },
        out / "model.pt",
    )
    return model, hist, Xva, out


# --- FIGURES


def save_grid(imgs, path, ncols=8):
    nrows = math.ceil(len(imgs) / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 1.1, nrows * 1.1))
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, im in zip(np.ravel(axs), imgs):
        ax.imshow(
            im.cpu().numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest"
        )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def prior_sample(model, n, out):
    save_grid(model.sample(n).squeeze(1), out / "samples.png", ncols=8)


# prior/posterior contours
@torch.no_grad()
def traversal(model, Xva, out):
    # Encodes 256 val images, ranks latent dims by mean analytic KL, sweeps the top min(10, D)
    mu_all, lv_all = model.encode(Xva[:256].to(DEV))
    order = torch.argsort(model.kl_divergence(mu_all, lv_all).mean(0), descending=True)[
        :10
    ].tolist()

    center, prior_var = model.prior_params()
    center, scale = center.detach(), prior_var.detach().sqrt()

    rows = []
    for d in order:
        z = center.expand(9, -1).clone()
        z[:, d] = center[d] + scale[d] * torch.linspace(-2, 2, 9, device=DEV)
        rows.append(model.decode_image(z).squeeze(1))
    save_grid(torch.cat(rows), out / "traversal.png", ncols=9)


@torch.no_grad()
def make_figures(model, Xva, out):
    model.eval()

    x = Xva[:8].to(DEV)
    mu, _ = model.encode(x)
    rec = model.decode_image(mu)
    save_grid(torch.cat([x, rec]).squeeze(1), out / "recon.png", ncols=8)

    # sample prior
    prior_sample(model, 16, out)
    plot_prior_posterior(model, Xva, out)

    traversal(model, Xva, out)

    ma, _ = model.encode(Xva[0:1].to(DEV))
    mb, _ = model.encode(Xva[1:2].to(DEV))
    t = torch.linspace(0, 1, 8, device=DEV).view(-1, 1)
    save_grid(
        model.decode_image((1 - t) * ma + t * mb).squeeze(1),
        out / "interp.png",
        ncols=8,
    )


def plot_history(hist, out):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3))
    ep = [r["epoch"] for r in hist]
    for ax, key, title in zip(
        axs,
        ("recon", "kl", "val_elbo"),
        ("recon NLL (nats)", "KL (nats)", "val ELBO (nats)"),
    ):
        ax.plot(ep, [r[key] for r in hist])
        ax.set_title(title)
        ax.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)


# Per-model, per-dataset experiments. Each dataset has its own base config
# (likelihood + capacity) and its own one-factor grid, so the same factor
# means the same thing on both datasets.
#
# Updated from the previous sweep's conclusions:
#   MNIST: D=50 is the new base; D=10/30 stay as comparisons, D=30 gets seeds.
#   FreyFace: D=6 (within the 4-8 plateau) is the new base; D=2/4/8/10 compare.
#   beta=4 is dropped (collapse), learned prior is dropped (gauge freedom).
#   Capacity smalls are dropped; only the borderline winners are seed-repeated.
#   Both likelihoods remain as a contrast (conclusions are r2-based, not ELBO).
EXPERIMENTS = {
    "vanilla": {
        "mnist": dict(
            base=dict(
                latent_dim=50,
                beta=1.0,
                prior="standard",
                likelihood="bernoulli",
                seed=0,
                epochs=50,
                bs=128,
                lr=1e-3,
                enc_dims=(32, 64, 128, 256),
                dec_dims=(32, 64, 128, 256),
            ),
            grid=[
                ("baseline", {}),
                ("baseline_s1", {"seed": 1}),
                ("baseline_s2", {"seed": 2}),
                ("latent_2", {"latent_dim": 2}),
                ("latent_10", {"latent_dim": 10}),
                ("latent_30", {"latent_dim": 30}),
                ("latent_30_s1", {"latent_dim": 30, "seed": 1}),
                ("latent_30_s2", {"latent_dim": 30, "seed": 2}),
                # Borderline capacity winner: repeat with seeds, don't retune.
                ("enc_large", {"enc_dims": (64, 128, 256, 512)}),
                ("enc_large_s1", {"enc_dims": (64, 128, 256, 512), "seed": 1}),
                ("enc_large_s2", {"enc_dims": (64, 128, 256, 512), "seed": 2}),
                # beta chosen by objective: 1 for the bound, 0.5 for recon.
                ("beta_0.5", {"beta": 0.5}),
                # Likelihood contrast (base is Bernoulli).
                ("likelihood_gaussian", {"likelihood": "gaussian"}),
            ],
        ),
        "freyface": dict(
            base=dict(
                latent_dim=6,
                beta=1.0,
                prior="standard",
                likelihood="gaussian",
                seed=0,
                epochs=500,
                bs=128,
                lr=1e-3,
                enc_dims=(32, 64, 128, 256),
                dec_dims=(32, 64, 128, 256),
            ),
            grid=[
                ("baseline", {}),
                ("baseline_s1", {"seed": 1}),
                ("baseline_s2", {"seed": 2}),
                ("latent_2", {"latent_dim": 2}),
                ("latent_4", {"latent_dim": 4}),
                ("latent_8", {"latent_dim": 8}),
                ("latent_10", {"latent_dim": 10}),
                # Borderline decoder-capacity winner: seed-repeat only.
                ("dec_large", {"dec_dims": (64, 128, 256, 512)}),
                ("dec_large_s1", {"dec_dims": (64, 128, 256, 512), "seed": 1}),
                ("dec_large_s2", {"dec_dims": (64, 128, 256, 512), "seed": 2}),
                # Recon-optimal beta; base beta=1 for the density comparison.
                ("beta_0.5", {"beta": 0.5}),
                # Likelihood contrast (base is Gaussian); seed-repeat it too.
                ("likelihood_bernoulli", {"likelihood": "bernoulli"}),
                ("likelihood_bernoulli_s1", {"likelihood": "bernoulli", "seed": 1}),
                ("likelihood_bernoulli_s2", {"likelihood": "bernoulli", "seed": 2}),
            ],
        ),
    },
}


def run(model_name, dataset, tag, overrides):
    spec = EXPERIMENTS[model_name][dataset]
    cfg = {**spec["base"], **overrides}
    name = f"{dataset}_{model_name}_{tag}"
    out = RUNS / name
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

    model, hist, Xva, out = train(dataset, name, model_name=model_name, **cfg)
    make_figures(model, Xva, out)
    plot_history(hist, out)

    metrics = evaluate(model, Xva)
    (out / "metrics.json").write_text(json.dumps(metrics))
    print("  kl/dim", np.round(np.array(metrics["kl_per_dim"]), 2))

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


def write_summary(run_rows):
    by_name = {}
    for path in RUNS.glob("*/done.json"):
        by_name[path.parent.name] = json.loads(path.read_text())
    for row in run_rows:
        by_name[row["name"]] = row

    # Posthoc KDE results (same columns as evals.kde_metrics) enrich rows that
    # predate the in-pipeline KDE step. Only missing keys are filled, so fresh
    # numeric values from evaluate() win over the CSV's strings.
    kde_path = RUNS / "kde_metrics.csv"
    if kde_path.exists():
        with open(kde_path, newline="") as handle:
            for extra in csv.DictReader(handle):
                target = by_name.get(extra.get("name"))
                if target is None:
                    continue
                for k, v in extra.items():
                    target.setdefault(k, v)

    merged = [by_name[name] for name in sorted(by_name)]

    fields = list(dict.fromkeys(k for r in merged for k in r))
    tmp = RUNS / "summary.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(merged)
    tmp.replace(RUNS / "summary.csv")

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
        fig.savefig(RUNS / "summary.png", dpi=120)
        plt.close(fig)
    return merged


if __name__ == "__main__":
    rows = [
        run(model_name, ds, tag, ov)
        for model_name, per_dataset in EXPERIMENTS.items()
        for ds, spec in per_dataset.items()
        for tag, ov in spec["grid"]
    ]
    rows = write_summary(rows)

    print(f"\n{'run':34s} {'recon':>8s} {'kl':>7s} {'val ELBO':>9s} {'active':>6s}")
    for r in rows:
        print(
            f"{r['name']:34s} {r['recon']:8.1f} {r['kl']:7.1f} "
            f"{r['val_elbo']:9.1f} {r['active_dims']:6d}"
        )
