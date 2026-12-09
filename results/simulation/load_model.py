"""Load float32 simulation weights into the shared PyTorch architecture."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def load_model(name):
    from training.legacy_v1 import LegacyLocalizer
    from training.model import Localizer

    model_info = json.loads((HERE / "models.json").read_text())[name]
    if model_info["version"] == 2:
        model = Localizer(rf_only=model_info["rf_only"])
    else:
        model = LegacyLocalizer()
    model.version = model_info["version"]
    with np.load(HERE / "weights" / (name + ".npz"), allow_pickle=False) as params:
        state = {key: torch.from_numpy(params[key]) for key in params.files}
    if name == "legacy_24":
        # The shared v1 forward expects 37 metadata and 33 sensor features.
        # Embed the historical kernels in that layout with zero coefficients
        # for the eleven metadata and nine sensor features added later.
        state["embed.weight"] = nn.functional.pad(state["embed.weight"], (0, 11))
        state["sensor1.weight"] = nn.functional.pad(state["sensor1.weight"], (0, 9))
    expected = model.state_dict()
    if state.keys() != expected.keys() or any(
        t.shape != expected[k].shape or t.dtype != torch.float32 or not t.isfinite().all()
        for k, t in state.items()
    ):
        raise ValueError("Invalid simulation model parameters")
    model.load_state_dict(state, strict=True)
    return model.eval()
