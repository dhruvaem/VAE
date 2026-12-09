import torch

from .base import BaseVAE
from .lvae import LadderVAE
from .vae import VAE
from .vanilla_vae import VanillaVAE

# Name -> class, used by train.py and mirroring config/<name>.yaml. A new model
# is one import, one entry, and one config file.
MODELS = {
    "vanilla": VanillaVAE,  # conv VAE
    "vae": VAE,  # hierarchical MLP VAE
    "lvae": LadderVAE,  # paper ladder model
}


def load_model(path, device="cpu"):
    """Rebuild a variant from a checkpoint written by train.train()."""
    ckpt = torch.load(path, map_location=device)
    model = MODELS[ckpt["model_name"]](**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


__all__ = ["BaseVAE", "VanillaVAE", "VAE", "LadderVAE", "MODELS", "load_model"]
