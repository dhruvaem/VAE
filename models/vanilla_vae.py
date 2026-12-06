"""Convolutional VanillaVAE (PyTorch-VAE) adapted to 28x28 / 28x20 inputs.

The original net assumes 64x64; here 4 stride-2 blocks bottom out at 2x2 from
32x32, so non-32 inputs are zero-padded to 32x32 on the way in and the decoder
output is cropped back to the original image shape. Loss and figures therefore
still work in the dataset's own resolution.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseVAE

LOG2PI = math.log(2 * math.pi)


class VanillaVAE(BaseVAE):
    def __init__(
        self,
        image_shape,
        latent_dim=10,
        enc_dims=(32, 64, 128, 256),
        dec_dims=(32, 64, 128, 256),
        prior="standard",
        likelihood="bernoulli",
        gauss_sigma=1.0,
    ):
        super().__init__()
        assert len(enc_dims) == len(dec_dims) == 4, "4 stride-2 blocks map 32x32 -> 2x2"
        self.image_shape = tuple(image_shape)  # (C, H, W)
        self.in_channels = self.image_shape[0]
        self.latent_dim = latent_dim
        self.prior = prior
        self.likelihood = likelihood
        # Resolved constructor args, so checkpoints and the summary record the
        # actual defaults instead of leaving enc_dims/dec_dims blank.
        self._config = dict(
            image_shape=self.image_shape,
            latent_dim=latent_dim,
            enc_dims=tuple(enc_dims),
            dec_dims=tuple(dec_dims),
            prior=prior,
            likelihood=likelihood,
            gauss_sigma=gauss_sigma,
        )
        # Fixed Gaussian variance (one scalar buffer), not a learned head.
        # A learned sigma absorbs reconstruction error, which would confound
        # the Bernoulli-vs-Gaussian experiment.
        self.register_buffer("gauss_logvar", torch.tensor(2 * math.log(gauss_sigma)))

        modules, c = [], self.in_channels
        for h in enc_dims:
            modules += [nn.Conv2d(c, h, 3, 2, 1), nn.BatchNorm2d(h), nn.LeakyReLU()]
            c = h
        self.encoder = nn.Sequential(*modules)
        self.fc_mu = nn.Linear(enc_dims[-1] * 4, latent_dim)
        self.fc_var = nn.Linear(enc_dims[-1] * 4, latent_dim)

        r = list(dec_dims)[::-1]
        self.dec_top = r[0]
        self.dec_in = nn.Linear(latent_dim, r[0] * 4)
        modules = []
        for i in range(len(r) - 1):
            modules += [
                nn.ConvTranspose2d(r[i], r[i + 1], 3, 2, 1, 1),
                nn.BatchNorm2d(r[i + 1]),
                nn.LeakyReLU(),
            ]
        self.decoder = nn.Sequential(*modules)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(r[-1], r[-1], 3, 2, 1, 1),
            nn.BatchNorm2d(r[-1]),
            nn.LeakyReLU(),
            nn.Conv2d(r[-1], self.in_channels, 3, 1, 1),
        )
        self.out_act = nn.Tanh() if likelihood == "gaussian" else nn.Identity()

        if prior == "learned":
            self.prior_mu = nn.Parameter(torch.zeros(latent_dim))
            self.prior_lv = nn.Parameter(torch.zeros(latent_dim))

    def _scale(self, x):
        # Gaussian likelihood is trained on 2x-1 targets so the tanh mean can
        # match the data range; Bernoulli keeps [0, 1]. Callers of the public
        # API always pass raw [0, 1] images.
        return x if self.likelihood == "bernoulli" else 2 * x - 1

    def _pad(self, x):
        # 4 stride-2 convolutions need 32x32 to reach the 2x2 linear head.
        h, w = x.shape[-2], x.shape[-1]
        ph, pw = 32 - h, 32 - w
        return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))

    def _crop(self, out):
        h, w = self.image_shape[-2:]
        top, left = (32 - h) // 2, (32 - w) // 2
        return out[..., top : top + h, left : left + w]

    def encode(self, x):
        h = self.encoder(self._pad(self._scale(x))).flatten(1)
        # Clamp log-variance: fc_var can emit large values early in training,
        # and exp(lv) overflows/underflows, taking the KL and loss to inf/nan.
        return self.fc_mu(h), self.fc_var(h).clamp(-8, 8)

    def decode(self, z):
        h = self.dec_in(z).view(-1, self.dec_top, 2, 2)
        # Output parameterization, not a display transform:
        #   Bernoulli -> raw logits, consumed by BCEWithLogits below;
        #   Gaussian  -> tanh mean in [-1, 1], matching the 2x-1 scaled input.
        # BaseVAE.decode_image maps both to [0, 1] for plotting only.
        return self._crop(self.out_act(self.final(self.decoder(h))))

    def kl_divergence(self, mu, logvar):
        # Closed-form KL(N(mu, e^lv) || N(pm, e^plv)) per dimension. Kept as a
        # (B, D) matrix rather than a scalar because train.py logs both the
        # scalar kl (sum over D) and kl_per_dim (mean over B). The alternative,
        # a 1-sample reparameterized estimate log q(z) - log p(z), is unbiased
        # but has variance comparable to the KL itself, so a per-dimension
        # profile built from it would be dominated by noise.
        zero = torch.zeros((), device=mu.device, dtype=mu.dtype)
        pm = self.prior_mu if self.prior == "learned" else zero
        plv = self.prior_lv.clamp(-8, 8) if self.prior == "learned" else zero
        return 0.5 * (plv - logvar + (logvar.exp() + (mu - pm) ** 2) / plv.exp() - 1)

    def reconstruction_loss(self, x, z):
        # Sum over pixels (nats), not mean. KL is per-datapoint, so the ELBO is
        # in nats only when recon is a sum. BCEWithLogits (rather than
        # sigmoid+BCE) is used because it is stable for saturated logits.
        x = self._scale(x)
        out = self.decode(z)
        if self.likelihood == "bernoulli":
            return (
                F.binary_cross_entropy_with_logits(out, x, reduction="none")
                .flatten(1)
                .sum(-1)
            )
        dlv = self.gauss_logvar
        return 0.5 * (((x - out) ** 2) / dlv.exp() + LOG2PI + dlv).flatten(1).sum(-1)

    def prior_params(self):
        # Overrides BaseVAE's N(0, I): a learned prior is a diagonal Gaussian
        # with trainable mean and log-variance. Returned as mean and variance.
        if self.prior == "learned":
            return self.prior_mu.detach(), self.prior_lv.detach().clamp(-8, 8).exp()
        return super().prior_params()
