import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import gaussian_kde
from torch.utils.data import DataLoader, TensorDataset

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG2PI = math.log(2 * math.pi)


def _batches(X, bs):
    return DataLoader(TensorDataset(X), batch_size=bs)


@torch.no_grad()
def evaluate_elbo(model, X, samples=5, batch_size=128):
    model.eval()
    rec = kl = 0.0
    kld = None
    for (xb,) in _batches(X, batch_size):
        terms = model.loss_function(xb.to(DEV), num_samples=samples)
        n = len(xb)
        rec += terms["recon"].item() * n
        kl += terms["kl"].item() * n
        kld = terms["kl_per_dim"] * n if kld is None else kld + terms["kl_per_dim"] * n
    rec, kl = rec / len(X), kl / len(X)
    return {
        "recon": rec,
        "kl": kl,
        "elbo": -(rec + kl),
        "kl_per_dim": (kld / len(X)).cpu(),
    }


@torch.no_grad()
def aggregate_posterior(model, X, n=2000, batch_size=256):
    """Aggregate posterior draws: one z ~ q(z|x) per image, repeated if needed.

    FreyFace has ~197 val images, so a single draw per image gave a thin cloud
    for the KDE and kNN probes. Revisiting images with fresh z draws keeps
    per-image weighting equal while filling the requested sample count.
    """
    reps = max(1, math.ceil(n / len(X)))
    Z, seen = [], 0
    for _ in range(reps):
        for (xb,) in _batches(X, batch_size):
            mu, lv = model.encode(xb.to(DEV))
            Z.append(model.reparameterize(mu, lv).cpu())
            seen += len(xb)
            if seen >= n:
                break
        if seen >= n:
            break
    return torch.cat(Z)[:n]


def _kl_gauss(m1, C1, m2, C2):
    """KL(N(m1, C1) || N(m2, C2)) for full covariances, in nats."""
    d = m1.numel()
    m1, m2, C1, C2 = m1.double(), m2.double(), C1.double(), C2.double()
    C2i = torch.linalg.inv(C2)
    _, logdet1 = torch.linalg.slogdet(C1)
    _, logdet2 = torch.linalg.slogdet(C2)
    diff = m2 - m1
    return float(
        0.5 * (torch.trace(C2i @ C1) + diff @ C2i @ diff - d + logdet2 - logdet1)
    )


@torch.no_grad()
def reconstruction_quality(model, X, batch_size=128):
    """MSE/PSNR/R^2 of posterior-mean recons, in [0, 1] pixel units.

    These are comparable across Bernoulli and Gaussian models, unlike the
    likelihood NLL. R^2 is against the per-pixel mean image (the trivial
    predictor), so 0 means "no better than the mean face".
    """
    mean_img = X.mean(0, keepdim=True)
    sst = float(((X - mean_img) ** 2).sum())  # total variation around mean
    ssr, n = 0.0, 0
    for (xb,) in _batches(X, batch_size):
        mu, _ = model.encode(xb.to(DEV))
        rec = model.decode_image(mu).cpu()  # residual error variation
        ssr += float(((rec - xb) ** 2).sum())
        n += xb.numel()
    mse = ssr / max(n, 1)
    return {
        "mse": mse,  # lower is better
        "psnr": 10 * math.log10(1.0 / max(mse, 1e-12)),  # higher is better
        # r2 -> 0 = no better than the mean face; <0 = worse than the trivial
        # predictor; 0.3–0.6 = real structure captured; →1 = near-perfect
        "r2": 1.0 - ssr / max(sst, 1e-12),
    }


@torch.no_grad()
def constant_recon_loss(model, X, batch_size=512):
    """recon_const:  NLL of the per-pixel mean image under the model's own likelihood.
    if recon is close to this, the model is barely better than predicting the average image.
    """
    mean_img = X.mean(0, keepdim=True).to(DEV)
    total = 0.0
    for (xb,) in _batches(X, batch_size):
        xb = xb.to(DEV)
        if model.likelihood == "bernoulli":
            p = mean_img.clamp(1e-6, 1 - 1e-6)
            nll = -(xb * p.log() + (1 - xb) * (1 - p).log())
            total += float(nll.flatten(1).sum(-1).sum())
        else:
            lv = getattr(model, "gauss_logvar", torch.zeros((), device=DEV))
            x, m = 2 * xb - 1, 2 * mean_img - 1
            nll = 0.5 * ((x - m) ** 2 / lv.exp() + LOG2PI + lv)
            total += float(nll.flatten(1).sum(-1).sum())
    return total / len(X)


@torch.no_grad()
def prior_coverage(model, Z, n_prior=1000, k=5):
    """kNN prior-hole probe against the aggregate posterior draws.

    prior_hole_frac = share of prior samples whose distance to the aggregate
    draws exceeds the 95th percentile of aggregate-to-aggregate kNN distance.
    ~0.05 is "prior and posterior occupy comparable regions";
    0.2+ means substantial prior mass sits in sparse latent regions, so prior
    samples are likely to decode poorly. High-D kNN is noisy

    prior_knn_ratio = median(prior distance) / median(aggregate distance).
    Unlike the Gaussian-fit KLs this sees multimodality, but kNN distances
    become noisy in high dimensions; read the ratio, not the absolute distance.

    """
    mean, var = model.prior_params()
    P = (
        mean + var.sqrt() * torch.randn(n_prior, model.latent_dim, device=mean.device)
    ).cpu()
    Z = Z.cpu()
    d_pz = torch.cdist(P, Z)
    d_zz = torch.cdist(Z, Z)
    d_zz.fill_diagonal_(float("inf"))
    kk = min(k, len(Z) - 1)
    kp = d_pz.topk(kk, largest=False).values.mean(1)
    kz = d_zz.topk(kk, largest=False).values.mean(1)
    thr = torch.quantile(kz, 0.95)
    return {
        "prior_hole_frac": float((kp > thr).float().mean()),
        "prior_knn_ratio": float(kp.median() / kz.median().clamp_min(1e-12)),
    }


@torch.no_grad()
def kde_metrics(model, Z, n_prior=2000, bw_method="scott", seed=0):
    """2D-KDE prior-hole metrics; only meaningful when latent_dim == 2.

    Fits a Gaussian KDE to the aggregate-posterior draws and evaluates it at
    prior samples. Unlike the Gaussian-fit KLs, this can see multimodality;
    unlike the kNN probe, it gives a density. Bandwidth-sensitive by design.
    """
    if model.latent_dim != 2:
        return {}
    z = Z.detach().cpu().double().numpy()
    mean, var = model.prior_params()
    gen = torch.Generator(device=mean.device).manual_seed(seed)
    p = (
        (mean + var.sqrt() * torch.randn(n_prior, 2, device=mean.device, generator=gen))
        .cpu()
        .double()
        .numpy()
    )

    kde = gaussian_kde(z.T, bw_method=bw_method)
    logp_agg = kde.logpdf(z.T)
    logp_prior = kde.logpdf(p.T)
    q05, q01 = np.quantile(logp_agg, [0.05, 0.01])
    return {
        # median KDE log-density at aggregate-posterior draws (the reference)
        "logp_agg_median": float(np.median(logp_agg)),
        # how much of the prior sits in high- vs low-density regions of the
        # data's latent cloud
        "logp_prior_median": float(np.median(logp_prior)),
        "logp_prior_p05": float(np.quantile(logp_prior, 0.05)),
        "logp_prior_p95": float(np.quantile(logp_prior, 0.95)),
        # ~0.05 = prior and aggregate densities are compatible at that quantile;
        # 0.1-0.2 = noticeable hole; 0.3+ = most of the prior is somewhere the
        # encoder rarely goes. Bandwidth-sensitive.
        "frac_prior_below_agg_p05": float((logp_prior < q05).mean()),
        "frac_prior_below_agg_p01": float((logp_prior < q01).mean()),
        # scale-free summary: ~1 = matched; <1 = prior samples are less likely
        # than aggregate samples (hole/thin region); >1 = prior is broader/wider
        # than the data cloud
        "median_density_ratio": float(
            np.exp(np.median(logp_prior) - np.median(logp_agg))
        ),
        "n_prior": int(n_prior),
        "kde_n_agg": len(z),
    }


@torch.no_grad()
def evaluate(model, X, samples=5, n_agg=2000):
    elbo = evaluate_elbo(model, X, samples=samples)
    Z = aggregate_posterior(model, X, n=n_agg)
    m_q = Z.mean(0)
    cov_q = (Z - m_q).T @ (Z - m_q) / max(len(Z) - 1, 1)

    pm, pv = model.prior_params()
    pm, pv = pm.detach().cpu(), pv.detach().cpu()
    C_p = torch.diag(pv)

    # Jitter keeps the full-covariance KL finite for collapsed latent dims.
    jitter = 1e-6 * torch.eye(model.latent_dim)
    kld = elbo["kl_per_dim"]
    pixels = X[0].numel()
    quality = reconstruction_quality(model, X)
    recon_const = constant_recon_loss(model, X)
    coverage = prior_coverage(model, Z)
    metrics = {
        "recon": elbo["recon"],
        "recon_per_pixel": elbo["recon"] / pixels,
        "recon_const": recon_const,
        "recon_excess": elbo["recon"] - recon_const,
        "mse": quality["mse"],
        "psnr": quality["psnr"],
        "r2": quality["r2"],
        "kl": elbo["kl"],
        "val_elbo": elbo["elbo"],
        "kl_per_dim": kld.tolist(),
        "active_dims": int((kld > 0.01).sum()),
        "dims_kl_gt_1": int((kld > 1.0).sum()),
        "post_mean_abs": float(m_q.abs().mean()),
        "post_std_mean": float(cov_q.diagonal().sqrt().mean()),
        "prior_mean_abs": float(pm.abs().mean()),
        "kl_postgauss_to_prior": _kl_gauss(m_q, cov_q + jitter, pm, C_p),
        "kl_prior_to_postgauss": _kl_gauss(pm, C_p, m_q, cov_q + jitter),
        **coverage,
        "n_eval": len(X),
        "n_agg": len(Z),
    }
    # Same-pipeline posthoc: D=2 runs get KDE metrics without a separate script.
    if model.latent_dim == 2:
        try:
            metrics.update(kde_metrics(model, Z))
        except Exception as exc:  # singular KDE (collapsed 2D posterior)
            print(f"[evaluate] KDE metrics skipped: {exc}")
    return metrics


@torch.no_grad()
def plot_prior_posterior(model, X, out, n=2000):
    Z = aggregate_posterior(model, X, n=n)
    D = model.latent_dim

    if D == 2:
        U, names, explained = torch.eye(2), ("$z_1$", "$z_2$"), 1.0
    else:
        Zc = Z - Z.mean(0)
        evals, evecs = torch.linalg.eigh(Zc.T @ Zc / max(len(Z) - 1, 1))
        U = evecs[:, -2:]  # top-2 PCs (eigh is ascending)
        ev = evals.tolist()
        tot = max(sum(ev), 1e-12)
        explained = sum(ev[-2:]) / tot
        names = (f"PC1 ({100*ev[-1]/tot:.1f}%)", f"PC2 ({100*ev[-2]/tot:.1f}%)")
    S = (Z @ U).numpy()  # scatter in 2D, offset preserved

    pm, pv = model.prior_params()
    pm, pv = pm.detach().cpu(), pv.detach().cpu()
    m = (U.T @ pm).numpy()
    C2 = ((U * pv[:, None]).T @ U).numpy() + 1e-6 * np.eye(2)  # prior projected to 2D

    sd = np.sqrt(np.diag(C2))
    lo = np.minimum(S.min(0), m - 3 * sd) - 0.5
    hi = np.maximum(S.max(0), m + 3 * sd) + 0.5
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200))
    d = np.stack([xx - m[0], yy - m[1]], -1)
    r2 = np.einsum("...i,ij,...j->...", d, np.linalg.inv(C2), d)
    dens = np.exp(-0.5 * r2)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.contourf(
        xx,
        yy,
        dens,
        levels=[np.exp(-8), np.exp(-4.5), np.exp(-2), np.exp(-0.5), 1.0],
        cmap="viridis",
    )
    ax.scatter(S[:, 0], S[:, 1], s=5, c="k", alpha=0.75)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_aspect("equal")
    tag = "N(0, I)" if model.prior == "standard" else "learned prior"
    ax.set_title(
        f"prior {tag} (contours) vs aggregate posterior ({len(Z)} z-draws)"
        + ("" if D == 2 else f"\n{100*explained:.0f}% of variance in 2 PCs")
    )
    fig.tight_layout()
    fig.savefig(out / "prior_posterior.png", dpi=130)
    plt.close(fig)
