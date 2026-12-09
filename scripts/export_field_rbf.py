"""Export a fitted Gaussian radial basis network to the field firmware header."""
import argparse
from pathlib import Path

import numpy as np


def parameters(source):
    with np.load(source, allow_pickle=False) as model:
        blocks = ("signal", "fading", "shape")
        sizes = (5, 9, 36)
        if tuple(model["blocks"]) != blocks:
            raise ValueError("expected signal, fading and shape blocks, in that order")
        mixing = model["block_weights"]
        if mixing.shape != (3,) or (mixing < 0).any():
            raise ValueError("expected three nonnegative block weights")
        arrays = {}
        for suffix in ("center", "scale"):
            arrays["field_" + suffix] = np.concatenate([
                np.broadcast_to(model[f"{name}_{suffix}"], (size,))
                for name, size in zip(blocks, sizes)
            ])
        if (arrays["field_scale"] <= 0).any():
            raise ValueError("feature scales must be positive")
        arrays["field_gain"] = np.repeat(np.sqrt(mixing / np.array(sizes)), sizes)
        arrays["field_clip"] = np.repeat([0, 1, 1], sizes)
        centers = model["centers"]
        if centers.ndim != 2 or centers.shape[1] != sum(sizes) or not len(centers):
            raise ValueError("expected a nonempty matrix of 50-dimensional centers")
        units = len(centers)
        widths = model["logwidth"]
        readout = model["output"]
        bias = model["bias"]
        if widths.shape != (units,) or readout.shape != (units, 2) or bias.shape != (2,):
            raise ValueError("width and XY output dimensions must match the centers")
        arrays.update(rbf_center=centers, rbf_width_inverse=.5 * np.exp(-2 * widths),
                      rbf_readout=readout, rbf_bias=bias)
        arrays = {k: np.asarray(v, dtype=np.float32).ravel() for k, v in arrays.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("model contains a nonfinite value")
    return arrays


def export(source, dest):
    arrays = parameters(source)
    lines = ["#pragma once", '#include "common/model/field/predict.h"']
    for name, values in arrays.items():
        lines.append(f"static constexpr float {name}[] = {{")
        for i in range(0, len(values), 8):
            lines.append("    " + ", ".join(f"{x:.9e}f" for x in values[i:i+8]) + ",")
        lines.append("};")
    lines.extend([
        "static inline void field_rbf_predict(const float input[50], float xy[2]) {",
        "  cps::field::predict_rbf(input, field_center, field_scale, field_gain, field_clip,",
        "                          rbf_center, rbf_width_inverse, rbf_readout, rbf_bias, xy);",
        "}", "",
    ])
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
