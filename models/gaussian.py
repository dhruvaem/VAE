"""Diagonal-Gaussian primitives shared by the hierarchical VAE modules."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)


def logvar_from_raw(raw):
    """Map an unconstrained linear output to a usable log-variance."""
    return torch.log(F.softplus(raw) + 1e-5).clamp(-10, 8)


def gaussian_kl(mu_q, lv_q, mu_p, lv_p):
    """KL(q || p) per datapoint and dimension, for diagonal Gaussians."""
    return 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1)


def gaussian_log_prob(z, mu, lv):
    return -0.5 * ((z - mu) ** 2 / lv.exp() + lv + LOG2PI)


def gaussian_product(data, teacher):
    """Precision-weighted product of two diagonal Gaussians, as mean/logvar."""
    mu_d, lv_d = data
    mu_t, lv_t = teacher
    pd, pt = torch.exp(-lv_d), torch.exp(-lv_t)
    var = 1.0 / (pd + pt + 1e-8)
    mu = (mu_d * pd + mu_t * pt) * var
    return mu, torch.log(var).clamp(-10, 8)


def std_normal(like):
    """The standard normal as (mean, logvar) tensors shaped like `like`."""
    return torch.zeros_like(like), torch.zeros_like(like)


class GaussianHead(nn.Module):
    """Linear head emitting a diagonal Gaussian's mean and log-variance."""

    def __init__(self, cin, dim):
        super().__init__()
        self.mu = nn.Linear(cin, dim)
        self.lv = nn.Linear(cin, dim)

    def forward(self, h):
        return self.mu(h), logvar_from_raw(self.lv(h))
