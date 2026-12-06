"""Out-of-distribution probe"""

import json, sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from models import load_model
from train import DEV, load_data

torch.manual_seed(0)
RUN = Path(
    sys.argv[1] if len(sys.argv) > 1 else "investigate/runs_mlp/mnist_vanilla_baseline"
)


def fit_to(x, shape):
    """Minimal transform to the model's (H, W): pad columns or bilinear-resize."""
    h, w = shape[-2:]
    if tuple(x.shape[-2:]) == (h, w):
        return x
    if x.shape[-2] == h and x.shape[-1] < w:  # 28x20 faces -> 28x28: pad columns
        d = w - x.shape[-1]
        return F.pad(x, (d // 2, d - d // 2, 0, 0))
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)


@torch.no_grad()
def scores(model, X, samples=4, bs=256):
    """Per-example ELBO = -mean_s recon - KL; higher = the model likes it more."""
    out = []
    for i in range(0, len(X), bs):
        xb = X[i : i + bs].to(DEV)
        mu, lv = model.encode(xb)
        rec = torch.stack(
            [
                model.reconstruction_loss(xb, model.reparameterize(mu, lv))
                for _ in range(samples)
            ]
        ).mean(0)
        out.append(-rec - model.kl_divergence(mu, lv).sum(-1))
    return torch.cat(out)


def auc(id_s, ood_s):
    """P(ELBO_id > ELBO_ood) by ranks; < 0.5 means the model ranks OOD higher."""
    n1, n2 = len(id_s), len(ood_s)
    r = torch.cat([id_s, ood_s]).argsort().argsort().float() + 1
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def fashion(shape):
    ds = torchvision.datasets.FashionMNIST(
        "data/FashionMNIST", train=False, transform=transforms.ToTensor(), download=True
    )
    return fit_to(torch.stack([x for x, _ in ds])[:2000], shape)


def main():
    cfg = json.loads((RUN / "config.json").read_text())
    model = load_model(RUN / "model.pt", device=DEV)
    H = model.image_shape
    Xid = load_data(cfg["dataset"])[1][:2000]
    id_s = scores(model, Xid)
    other = "freyface" if cfg["dataset"] == "mnist" else "mnist"
    sets = {
        f"other:{other}": fit_to(load_data(other)[1][:2000], H),
        "black": fit_to(torch.zeros(200, 1, 28, 28), H),
        "1 pixel": fit_to(F.pad(torch.ones(200, 1, 1, 1), (14, 13, 14, 13)), H),
    }
    try:
        sets["fashionmnist"] = fashion(H)
    except Exception as exc:
        print(f"fashionmnist: skipped ({exc})")

    print(
        f"run {RUN}  ID={cfg['dataset']}  n_id={len(id_s)}  samples=4\n"
        f"{'set':<16}{'AUC':>7}{'outranked':>11}{'mean ELBO':>12}"
    )
    rows = {}
    for k, X in sets.items():
        s = scores(model, X)
        a = auc(id_s, s)
        rows[k] = (s, a)
        note = "   <- a non-digit beats most real ones" if a < 0.5 else ""
        print(f"{k:<16}{a:7.3f}{1 - a:11.3f}{float(s.mean()):12.1f}{note}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    id_and_ood = {"in-distribution": (id_s, 1.0), **rows}
    for j, (k, (s, _)) in enumerate(id_and_ood.items()):
        ax[0].scatter(
            -s.cpu(),
            torch.full_like(s.cpu(), j) + 0.08 * torch.randn(len(s)),
            s=3,
            alpha=0.35,
            c="0.6" if k == "in-distribution" else None,
            label=k,
        )
    ax[0].axvline(-float(id_s.median()), c="k", lw=1, ls="--", label="ID median")
    ax[0].set_yticks(range(len(id_and_ood)), labels=list(id_and_ood))
    ax[0].set(
        xscale="log",
        xlabel="-ELBO (nats, log scale)",
        title="higher ELBO = further left; ID leftmost",
    )
    ax[0].legend(fontsize=7, loc="lower right")
    worst = Xid[id_s.argsort()[:6].cpu()]
    tile = torch.cat(
        list(
            torch.cat(
                [
                    fit_to(torch.zeros(1, 1, 28, 28), H),
                    fit_to(F.pad(torch.ones(1, 1, 1, 1), (14, 13, 14, 13)), H),
                    worst,
                ],
                0,
            )
        ),
        -1,
    )[0]
    ax[1].imshow(tile.cpu(), cmap="gray", vmin=0, vmax=1)
    ax[1].axis("off")
    ax[1].set_title(
        f"black ({rows['black'][0].mean():.0f}), 1 pixel ({rows['1 pixel'][0].mean():.0f}), then the 6 digits they outrank"
    )
    fig.savefig("investigate/ood_probe.png", dpi=120, bbox_inches="tight")
    print("\nwrote investigate/ood_probe.png")


if __name__ == "__main__":
    main()
