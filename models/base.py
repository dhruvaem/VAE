from abc import ABC, abstractmethod
from typing import Dict, Tuple

import torch
from torch import nn

Tensor = torch.Tensor


class BaseVAE(nn.Module, ABC):
    likelihood: str = "bernoulli"
    prior: str = "standard"

    def __init__(self):
        super().__init__()

    @abstractmethod
    def encode(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Posterior mean and log-variance for x; each (B, latent_dim)."""

    @abstractmethod
    def decode(self, z: Tensor) -> Tensor:
        """Likelihood parameters for z, in the likelihood's natural space."""

    @abstractmethod
    def reconstruction_loss(self, x: Tensor, z: Tensor) -> Tensor:
        """-log p(x | z) per datapoint, summed over pixels: (B,)."""

    @abstractmethod
    def kl_divergence(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """KL(q(z|x) || p(z)) per datapoint and dimension: (B, latent_dim)."""

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        return mu + (0.5 * logvar).exp() * torch.randn_like(mu)

    def prior_params(self) -> Tuple[Tensor, Tensor]:
        dev = next(self.parameters()).device
        return (
            torch.zeros(self.latent_dim, device=dev),
            torch.ones(self.latent_dim, device=dev),
        )

    def decode_image(self, z: Tensor) -> Tensor:
        """Render z as a mean image in [0, 1]"""
        out = self.decode(z)
        return torch.sigmoid(out) if self.likelihood == "bernoulli" else (out + 1) / 2

    def forward(self, x: Tensor):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar

    def loss_function(
        self, x: Tensor, beta: float = 1.0, num_samples: int = 1
    ) -> Dict[str, Tensor]:
        """ELBO terms for a raw [0, 1] batch.

        beta weights the training objective only; callers report the unweighted
        kl / val ELBO, so beta != 1 is still scored on the true bound.
        kl_per_dim is the batch mean per dimension (D,), not the per-image KL.
        """
        mu, logvar = self.encode(x)
        if num_samples == 1:
            rec = self.reconstruction_loss(x, self.reparameterize(mu, logvar)).mean()
        else:
            rec = torch.stack(
                [
                    self.reconstruction_loss(x, self.reparameterize(mu, logvar))
                    for _ in range(num_samples)
                ]
            ).mean()
        kld = self.kl_divergence(mu, logvar)
        kl = kld.sum(-1).mean()
        return {
            "loss": rec + beta * kl,
            "recon": rec.detach(),
            "kl": kl.detach(),
            "kl_per_dim": kld.mean(0).detach(),
        }

    def elbo_per_datapoint(self, x: Tensor, num_samples: int = 1) -> Tensor:
        """-(log p(x)) lower bound per datapoint: (B,), higher is better."""
        total = 0.0
        for _ in range(num_samples):
            mu, logvar = self.encode(x)
            total = (
                total
                + self.reconstruction_loss(x, self.reparameterize(mu, logvar))
                + self.kl_divergence(mu, logvar).sum(-1)
            )
        return -(total / num_samples)

    def sample(self, num_samples: int) -> Tensor:
        """Ancestral draws: z ~ p(z), rendered through decode_image."""
        mean, var = self.prior_params()
        z = mean + var.sqrt() * torch.randn(
            num_samples, self.latent_dim, device=mean.device
        )
        return self.decode_image(z)

    def generate(self, x: Tensor) -> Tensor:
        """Reconstruct x from its posterior mean."""
        mu, _ = self.encode(x)
        return self.decode_image(mu)

    def config(self) -> dict:
        """Constructor kwargs needed to rebuild this exact model."""
        return dict(getattr(self, "_config", {}))
