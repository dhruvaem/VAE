import torch

from .base import BaseVAE
from .vanilla_vae import VanillaVAE

# Name -> class, used by train.py. A new variant is one import + one entry.
MODELS = {
    "vanilla": VanillaVAE,
}


def load_model(path, device="cpu"):
    """Rebuild a variant from a checkpoint written by train.train()."""
    ckpt = torch.load(path, map_location=device)
    model = MODELS[ckpt["model_name"]](**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


__all__ = ["BaseVAE", "VanillaVAE", "MODELS", "load_model"]
