"""Hierarchical MLP VAE: L rungs of diagonal Gaussians, bottom-up inference."""

import math
from typing import List, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseVAE
from .gaussian import GaussianHead, gaussian_kl, gaussian_log_prob, std_normal


class Inference(NamedTuple):
    """One posterior draw: output logits and the per-rung z, q, p."""

    logits: torch.Tensor
    z: List[torch.Tensor]
    q: List[tuple]
    p: List[tuple]


def _mlp(cin, width, batchnorm):
    layers = [nn.Linear(cin, width)]
    if batchnorm:
        layers.append(nn.BatchNorm1d(width))
    layers += [nn.LeakyReLU(0.1), nn.Linear(width, width)]
    if batchnorm:
        layers.append(nn.BatchNorm1d(width))
    layers.append(nn.LeakyReLU(0.1))
    return nn.Sequential(*layers)


class Rung(nn.Module):
    """One hierarchy connection: an MLP trunk feeding a Gaussian head."""

    def __init__(self, cin, hidden, out_dim, batchnorm):
        super().__init__()
        self.trunk = _mlp(cin, hidden, batchnorm)
        self.head = GaussianHead(hidden, out_dim)

    def forward(self, x):
        return self.head(self.trunk(x))


class VAE(BaseVAE):
    def __init__(
        self,
        image_shape,
        latent_sizes=(64, 32, 16, 8, 4),
        hidden_sizes=(512, 256, 128, 64, 32),
        batchnorm=True,
        likelihood="bernoulli",
    ):
        super().__init__()
        self.image_shape = tuple(image_shape)
        self.in_features = int(torch.tensor(self.image_shape).prod())
        self.latent_sizes = tuple(latent_sizes)
        self.hidden_sizes = tuple(hidden_sizes)
        assert len(self.latent_sizes) == len(self.hidden_sizes), "one width per layer"
        assert likelihood == "bernoulli", "paper models use a Bernoulli output"
        self.L = len(self.latent_sizes)
        self.latent_dim = sum(self.latent_sizes)
        self.batchnorm = batchnorm
        self.likelihood = likelihood
        self.prior = "standard"
        self._config = dict(
            image_shape=self.image_shape,
            latent_sizes=self.latent_sizes,
            hidden_sizes=self.hidden_sizes,
            batchnorm=batchnorm,
            likelihood=likelihood,
        )
        self._build()
        self._init_weights()

    def _build(self):
        # Bottom-up: rung i takes pixels (i == 0) or the previous rung's latent.
        self.bu = nn.ModuleList(
            [
                Rung(
                    self.in_features if i == 0 else self.latent_sizes[i - 1],
                    self.hidden_sizes[i],
                    self.latent_sizes[i],
                    self.batchnorm,
                )
                for i in range(self.L)
            ]
        )
        # Generative priors p(z_i | z_i+1): the same stack, run descending.
        self.gen = self._stack(self.latent_sizes[1:], self.latent_sizes[:-1])

        self.dec = _mlp(self.latent_sizes[0], self.hidden_sizes[0], self.batchnorm)
        self.out = nn.Linear(self.hidden_sizes[0], self.in_features)

    def _stack(self, in_dims, out_dims):
        """One Rung per connection i -> i+1."""
        return nn.ModuleList(
            Rung(cin, self.hidden_sizes[i + 1], cout, self.batchnorm)
            for i, (cin, cout) in enumerate(zip(in_dims, out_dims))
        )

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)
        # var = softplus(raw) starts near 1, as in the paper's b_init_var.
        for module in self.modules():
            if isinstance(module, GaussianHead):
                nn.init.constant_(module.lv.bias, 1.0)

    def _bottom_up(self, x):
        """q(z_i | z_i-1) for every rung, sampled ascending."""
        h, q, z = x.flatten(1), [], []
        for rung in self.bu:
            q.append(rung(h))
            z.append(self.reparameterize(*q[-1]))
            h = z[-1]
        return q, z

    def _priors(self, z):
        """p(z_i | z_i+1) for every rung; the top rung is N(0, I)."""
        p = [None] * self.L
        p[-1] = std_normal(z[-1]) # stdnorm assumption for top layer
        for i in reversed(range(self.L - 1)): # topdown prior
            p[i] = self.gen[i](z[i + 1])
        return p

    def _infer(self, x):
        q, z = self._bottom_up(x)
        return Inference(self._render(z[0]), z, q, self._priors(z))

    def _render(self, z0):
        return self.out(self.dec(z0))

    def _recon_sum(self, logits, x):
        """-log p(x | z) per datapoint, summed over pixels: nats."""
        flat = x.flatten(1)
        return F.binary_cross_entropy_with_logits(logits, flat, reduction="none").sum(1)

    def _terms(self, x):
        inf = self._infer(x)
        kl_units = [gaussian_kl(*inf.q[i], *inf.p[i]) for i in range(self.L)]
        return self._recon_sum(inf.logits, x), sum(k.sum(1) for k in kl_units), kl_units

    def _mean_terms(self, x, num_samples):
        recs, kls, kl_units = [], [], None
        for _ in range(num_samples):
            rec, kl, units = self._terms(x)
            recs.append(rec)
            kls.append(kl)
            if kl_units is None:
                kl_units = units
            else:
                kl_units = [a + b for a, b in zip(kl_units, units)]
        return (
            torch.stack(recs).mean(0),
            torch.stack(kls).mean(0),
            [k / num_samples for k in kl_units],
        )

    def loss_function(self, x, beta=1.0, num_samples=1):
        rec, kl, kl_units = self._mean_terms(x, num_samples)
        return {
            "loss": (rec + beta * kl).mean(),
            "recon": rec.mean().detach(),
            "kl": kl.mean().detach(),
            "kl_per_dim": torch.cat([k.mean(0) for k in kl_units]).detach(),
            "kl_per_layer": torch.stack([k.sum(1).mean() for k in kl_units]).detach(),
        }

    def _sample_log_probs(self, inf, params):
        return sum(
            gaussian_log_prob(inf.z[i], *params[i]).sum(1) for i in range(self.L)
        )

    @torch.no_grad()
    def iwae_bound(self, x, n_samples=100):
        logws = []
        for _ in range(n_samples):
            inf = self._infer(x)
            logws.append(
                -self._recon_sum(inf.logits, x)
                + self._sample_log_probs(inf, inf.p)
                - self._sample_log_probs(inf, inf.q)
            )
        return torch.logsumexp(torch.stack(logws), 0) - math.log(n_samples)

    def elbo_per_datapoint(self, x, num_samples=1):
        """-(recon + sum_i KL_i) per datapoint, correct for VAE and LadderVAE."""
        rec, kl, _ = self._mean_terms(x, num_samples)
        return -(rec + kl)

    def encode(self, x):
        inf = self._infer(x)
        return (
            torch.cat([m for m, _ in inf.q], -1),
            torch.cat([v for _, v in inf.q], -1),
        )

    def decode(self, z):
        """Render a flat latent (one draw of the full hierarchy) through rung 0."""
        return self._render(z[..., : self.latent_sizes[0]]).view(-1, *self.image_shape)

    def reconstruction_loss(self, x, z):
        return self._recon_sum(self.decode(z), x)

    def kl_divergence(self, mu, lv):
        # The prior is conditional per layer (p(z_i|z_i+1)), so the bound cannot
        # be recovered from concatenated q params alone. Callers must use the
        # model-aware helpers instead of silently scoring against N(0, I).
        raise NotImplementedError(
            "VAE has per-layer conditional priors; use kl_per_unit(x) or "
            "elbo_per_datapoint(x)"
        )

    def sample(self, num_samples):
        """Ancestral draw from the conditional prior, top rung first."""
        zs = [None] * self.L
        zs[-1] = torch.randn(
            num_samples,
            self.latent_sizes[-1],
            device=next(self.parameters()).device,
        )
        for i in reversed(range(self.L - 1)):
            zs[i] = self.reparameterize(*self.gen[i](zs[i + 1]))
        return self.decode_image(torch.cat(zs, -1))

    def posterior_layers(self, x):
        """One inference draw per layer, for PCA of q(z_i|...)."""
        return self._infer(x).z

    def kl_per_unit(self, x):
        """(B, D_i) analytic KL per layer, for active-unit and layerwise metrics."""
        inf = self._infer(x)
        return [gaussian_kl(*inf.q[i], *inf.p[i]) for i in range(self.L)]
