"""Figures built from a trained VAE checkpoint: grids, latent traversals, curves."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evals import DEV, plot_prior_posterior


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

    if hist and "kl_per_layer" in hist[0]:
        fig, ax = plt.subplots(figsize=(5, 3))
        for i in range(len(hist[0]["kl_per_layer"])):
            ax.plot(ep, [r["kl_per_layer"][i] for r in hist], label=f"z{i + 1}")
        ax.set_title("KL per layer (nats)")
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "kl_layers.png", dpi=120)
        plt.close(fig)
