"""Ladder VAE: the hierarchical VAE plus top-down inference (Sønderby et al., 2016).

Each rung's posterior is a precision-weighted merge of the bottom-up likelihood
and a top-down prediction from the rung above, so q(z_i) sees both directions.
The top-down stack is built with the same Rung shape as the generative priors.
"""

from .gaussian import gaussian_product, std_normal
from .vae import Inference, VAE


class LadderVAE(VAE):
    def _build(self):
        super()._build()
        self.td = self._stack(self.latent_sizes[1:], self.latent_sizes[:-1])

    def _bottom_up(self, x):
        h, q = x.flatten(1), []
        for rung in self.bu:
            q.append(rung(h))
            h = q[-1][0]
        z = [None] * (self.L - 1) + [self.reparameterize(*q[-1])]
        return q, z

    def _infer(self, x):
        bu, z = self._bottom_up(x)
        q, p = list(bu), [None] * self.L
        p[-1] = std_normal(z[-1])
        for i in reversed(range(self.L - 1)):
            p[i] = self.gen[i](z[i + 1])
            q[i] = gaussian_product(bu[i], self.td[i](z[i + 1]))
            z[i] = self.reparameterize(*q[i])
        return Inference(self._render(z[0]), z, q, p)
