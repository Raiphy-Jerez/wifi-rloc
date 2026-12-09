import torch
from .model import Localizer
from .legacy_v1 import LegacyLocalizer


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    version = ck.get("model_version", 1)
    model = Localizer(rf_only=ck.get("rf_only", False)) if version == 2 else LegacyLocalizer()
    model.version = version
    model.load_state_dict(ck["state_dict"])
    return model, ck
