"""
Hypothesis: A diagonal Gaussian q cannot represent a multimodal posterior.

p(z) = N(0, I_2) and p(x|z) = N(x; A@(z*z)+c, sigma^2 I_4).  f is even in each
coordinate, so the true posterior has 4 modes at the sign flips of z0.
"""

import math
from pathlib import Path

import matplotlib
from torch._C import _load_for_lite_interpreter_from_buffer

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

torch.manual_seed(0)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG2PI = math.log(2 * math.pi)

A = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.2, 0.1], [-0.3, 0.4]], device=DEV)
C = torch.tensor([0.1, -0.2, 0.05, 0.0], device=DEV)
SIGMA = 0.05  # small, so the four modes are well separated
Z0 = torch.tensor([1.2, 0.9], device=DEV)
GRID, SPAN = 601, 2.2


def f(z):
    # decoder mean - vae analog
    return (z * z) @ A.T + C


def log_joint(x, z):
    """log p(x, z) = log p(z) + log p(x|z), unnormalised"""
    r = (x - f(z)) / SIGMA
    ll = -0.5 * (r * r).sum(-1) - 0.5 * A.shape[0] * (LOG2PI + 2 * math.log(SIGMA))
    return -0.5 * (z * z).sum(-1) - LOG2PI + ll


@torch.no_grad()
def true_posterior(x):
    """Exact log p(z|x) and log p(x) by quadrature; dz is the cell area."""
    g = torch.linspace(-SPAN, SPAN, GRID, device=DEV)
    z = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(
        -1, 2
    )  # representation of z that turns an intractable integral into a sum
    dz, lp = (g[1] - g[0]) ** 2, log_joint(x, z)
    logz = torch.logsumexp(lp, 0) + torch.log(dz)  # evidence, log p(x)
    log_posterior = lp - logz  # log p(z|x)
    return logz, log_posterior, g


def best_diagonal_q(x, logz, n=20_000, steps=600):
    # Minimise KL(q||p_true); start at one mode, where zero-forcing KL puts it.
    mu = Z0.clone().requires_grad_(True)  # start on a mode
    ls = torch.full((2,), math.log(0.1), device=DEV, requires_grad=True)  # log sigma
    opt = torch.optim.Adam([mu, ls], lr=0.02)

    def logq(z):
        # gaussian prior
        return -0.5 * ((z - mu) / ls.exp()).pow(2).sum(-1) - ls.sum() - LOG2PI

    for _ in range(steps):
        opt.zero_grad()  # Adam accumulates into .grad; reset every step
        z = mu + ls.exp() * torch.randn(n, 2, device=DEV)  # reparametrize
        mekl = (logq(z) - (log_joint(x, z) - logz)).mean()  # monte carlo estiamte of KL
        mekl.backward()
        opt.step()
        with torch.no_grad():
            ls.clamp_(-5.0, 0.5)
    with torch.no_grad():
        z = mu + ls.exp() * torch.randn(100_000, 2, device=DEV)
        kl = (logq(z) - (log_joint(x, z) - logz)).mean().item()
    return mu.detach(), ls.exp().detach(), kl


def main():
    x = f(Z0)  # the one observation
    logz, logp, g = true_posterior(x)  # (evidence, posterior, grid)
    mu, sigma, kl = best_diagonal_q(x, logz)
    n_modes = 2 ** Z0.numel()  # a free sign per latent coordinate

    print(
        f"""DIAGONAL GAUSSIAN vs MULTIMODAL POSTERIOR
        - z0={tuple(Z0.tolist())}  x={tuple(x.tolist())}  sigma={SIGMA}
        - true posterior {n_modes} modes (sign flips of z0), equal mass;  log p(x) = {float(logz):.4f}
        - best diagonal q  mu={tuple(round(v, 3) for v in mu.tolist())}  sigma={tuple(round(v, 3) for v in sigma.tolist())}
        - KL(q || p_true)  {kl:.4f} = ln({n_modes}) {math.log(n_modes):.4f} + {kl - math.log(n_modes):.4f} (shape)   <- ELBO = {float(logz) - kl:.4f}"""
    )

    # Marginal over z1: sum out z2, weight by spacing (not cell area) to normalise.
    gn = g.cpu().numpy()
    pm = (logp.exp().reshape(GRID, GRID).sum(1) * (g[1] - g[0])).cpu().numpy()
    qm = (
        (
            torch.exp(-0.5 * ((g - mu[0]) / sigma[0]) ** 2)
            / (sigma[0] * math.sqrt(2 * math.pi))
        )
        .cpu()
        .numpy()
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(gn, pm, color="tab:orange", alpha=0.5, label="true $p(z_1|x)$")
    ax.plot(gn, qm, color="tab:blue", lw=2, label="best diagonal q")
    ax.set(
        xlim=(-SPAN, SPAN),
        xlabel="$z_1$",
        ylabel="density",
        title=f"{n_modes} true modes vs 1; KL = {kl:.2f} nats",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    Path("investigate").mkdir(exist_ok=True)
    fig.savefig("./investigate/posterior_gap.png", dpi=140, bbox_inches="tight")
    print("wrote investigate/posterior_gap.png")


if __name__ == "__main__":
    main()
