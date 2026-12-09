import json, math, sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from models import load_model
from train import DEV, load_data

torch.manual_seed(0)
LOG2PI = math.log(2 * math.pi)
RUN = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else "runs/vanilla/mnist_vanilla_latent_2"
)


def log_p(z):
    return -0.5 * (z * z).sum(-1) - LOG2PI


@torch.no_grad()
def log_qbar(z, mu, sd, chunk=250):
    """Exact log qbar(z) (aggregate posterior): mixture of q(z|x_n), chunked over data to bound memory."""
    parts = []
    for i in range(0, len(mu), chunk):
        m, s = mu[i : i + chunk], sd[i : i + chunk]
        d = ((z[:, None] - m[None]) / s[None]).pow(2).sum(-1)
        parts.append(torch.logsumexp(-0.5 * d - s.log().sum(-1), 1))
    return torch.logsumexp(torch.stack(parts), 0) - math.log(len(mu)) - LOG2PI


def main():
    cfg = json.loads((RUN / "config.json").read_text())
    model = load_model(RUN / "model.pt", device=DEV)
    if model.latent_dim != 2:
        sys.exit("needs a 2-D latent; use evals.prior_coverage for high-D runs")
    _, Xva, _ = load_data(cfg["dataset"])
    n_agg = min(2000, len(Xva))

    with torch.no_grad():
        mu, lv = model.encode(Xva[:n_agg].to(DEV))
        sd = (0.5 * lv).exp()

        # Hole score for prior draws: log(qbar/p). Very negative = deep hole.
        P = torch.randn(8000, 2, device=DEV)
        ratio = log_qbar(P, mu, sd) - log_p(P)
        kl_pq, se = -ratio.mean().item(), ratio.std().item() / math.sqrt(len(P))
        hole, excess = (ratio < math.log(0.01)).float().mean().item(), (
            ratio > 0
        ).float().mean().item()

        # Reverse direction: draw from qbar by picking a datum, then its q(z|x).
        k = torch.randint(0, n_agg, (20_000,))
        zq = mu[k] + sd[k] * torch.randn(20_000, 2, device=DEV)
        kl_qp = (log_qbar(zq, mu, sd) - log_p(zq)).mean().item()

        print(
            f"""PRIOR HOLES: p(z) vs aggregate posterior qbar(z)
        - run {RUN}  latent=2  data={cfg['dataset']}  N={n_agg}  prior_draws={len(P)}
        - KL(p || qbar)  {kl_pq:6.3f} +/- {se:.3f}   <- holes: prior mass where qbar is small
        - KL(qbar || p)  {kl_qp:6.3f}
        - prior mass qbar<1%p: {hole:5.3f} | qbar>p: {excess:5.3f} | median log(qbar/p): {ratio.median().item():6.3f}"""
        )

        # Deciles: rank the 8000 prior draws by hole score log(qbar/p), then
        # split into 10 equal-mass bins. Decile 1 = deepest holes, 10 = best
        # covered. Read a row:
        #   log(qbar/p) : median score in the bin; -18 means qbar ~ e^-18 * p,
        #                 so the decoder has effectively never seen these z.
        #   cycle       : ||encode(decode_image(z)) - z||, off-manifold drift.
        #   nn_mse      : decoded image's distance to the nearest real image.
        # Early deciles very negative AND worse cycle/nn_mse => real holes that
        # hurt decoding. A qbar matching p would give a flat table. (No
        # threshold, unlike "qbar<1%p"; the ranking is threshold-free.)
        order = ratio.argsort()
        P, ratio = P[order], ratio[order]
        real = Xva[:1000].to(DEV).flatten(1)
        print("\ndecile  median log(qbar/p)  cycle  nn_mse   (1 = deepest holes)")
        imgs = []
        for d, idx in enumerate(torch.tensor_split(torch.arange(len(P)), 10), 1):
            z = P[idx][:200]
            img = model.decode_image(z)
            cyc = ((model.encode(img)[0] - z) ** 2).sum(-1).sqrt().mean().item()
            nn = torch.cdist(img.flatten(1), real).min(1).values.mean().item()
            print(f"{d:6d} {ratio[idx].median().item():12.3f} {cyc:6.3f} {nn:7.3f}")
            imgs.append(img)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
        th = torch.linspace(0, 2 * math.pi, 200)
        for s in (1, 2, 3):
            ax[0].plot(s * th.cos(), s * th.sin(), c="0.6", lw=1, ls="--")
        pts = ax[0].scatter(
            P[:, 0].cpu(),
            P[:, 1].cpu(),
            c=ratio.clamp(-6, 2).cpu(),
            s=4,
            cmap="RdBu",
            vmin=-6,
            vmax=2,
        )
        ax[0].scatter(mu[:, 0].cpu(), mu[:, 1].cpu(), s=1, c="k", alpha=0.25)
        ax[0].set(
            xlim=(-3.5, 3.5),
            ylim=(-3.5, 3.5),
            xlabel="$z_1$",
            ylabel="$z_2$",
            title="prior draws by log($\\bar{q}/p$); red = hole",
        )
        ax[0].set_aspect("equal")
        fig.colorbar(pts, ax=ax[0], fraction=0.046)
        strip = torch.cat(
            [torch.cat(list(imgs[0][:8]), -1), torch.cat(list(imgs[-1][:8]), -1)], -2
        )
        ax[1].axis("off")
        ax[1].imshow(strip[0].cpu(), cmap="gray", vmin=0, vmax=1)
        ax[1].set_title("decodes: worst decile (top) vs best decile (bottom)")
    Path("investigate").mkdir(exist_ok=True)
    fig.savefig("investigate/prior_holes.png", dpi=120, bbox_inches="tight")
    print("\nwrote investigate/prior_holes.png")


if __name__ == "__main__":
    main()
