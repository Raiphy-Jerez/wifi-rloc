"""Export the calibrated one-second RSSI/CSI park model for the portable C++ predictor."""
import argparse
from pathlib import Path

import numpy as np


def export(source, dest):
    with np.load(source) as f:
        names = f["blocks"].tolist()
        if names != ["signal", "fading", "shape"]:
            raise ValueError("C++ predictor requires the one-second signal/fading/shape layout")
        lengths = (5,9,36)
        template = f["template"]
        outputs = f["weights"]
        if template.shape != (len(outputs), sum(lengths)) or outputs.shape[1:] != (2,):
            raise ValueError("invalid template shape")
        arrays = {
            "vectors":template,
            "weights":outputs,
            "centers":np.concatenate([np.broadcast_to(f[name+"_center"],n) for name,n in zip(names,lengths)]),
            "inverse_scales":np.concatenate([1/np.broadcast_to(f[name+"_scale"],n) for name,n in zip(names,lengths)]),
            "feature_weights":np.repeat(np.sqrt(f["block_weights"]/np.array(lengths)),lengths),
        }
        trend=f["trend"]
        inverse_width=1/(2*float(f["width"])**2)
    if any(not np.isfinite(a).all() for a in [*arrays.values(),trend,inverse_width]):
        raise ValueError("nonfinite model value")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("w") as out:
        out.write('#pragma once\n#include "common/model/park_fingerprint.h"\nnamespace cps { namespace park { namespace site {\n')
        for name, array in arrays.items():
            v=np.asarray(array,dtype=np.float32).ravel()
            out.write(f"static constexpr float {name}[] = {{\n")
            for i in range(0,len(v),8):
                out.write("    "+", ".join(f"{x:.9e}f" for x in v[i:i+8])+",\n")
            out.write("};\n")
        out.write("static constexpr Model model = {"+str(len(template))+", vectors, weights, centers, inverse_scales, feature_weights, "
                  +"{"+", ".join(f"{x:.9e}f" for x in trend)+"}, "+f"{inverse_width:.9e}f"+"};\n}}}\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    export(args.source,args.output)
