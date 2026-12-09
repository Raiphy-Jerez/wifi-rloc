"""Compare the six-capture predictions against an existing model at identical epochs."""
import json
import numpy as np

from host_domain import OUT,FIELD
from calibrate_rssi import evaluate


def main():
    def read(path):
        with np.load(path) as data:
            order=np.argsort(data["epochs"])
            return tuple(data[k][order] for k in ("epochs","fold","truth","pred"))
    times,folds,truth,domain=read(OUT/"whole-capture-predictions.npz")
    t,f,y,older=read(FIELD/"combined-history/whole-capture-predictions.npz")
    np.testing.assert_array_equal(t,times)
    np.testing.assert_array_equal(f,folds)
    np.testing.assert_allclose(y,truth)
    result=json.loads((OUT/"whole-capture-results.json").read_text())
    lines=["# Six whole-capture field refits","",
           "Each fold trained fresh synthetic and field models for both seeds. Field input normalization, simulation adjustment and range/region calibration used only the other five captures. The fixed recipe and surveyed site geometry were established on the same outing. Every evaluated timestamp had a measured RTK reference and appeared once. All RF inference was causal and used surveyed geometry and passive observations.","",
           "| Held-out capture | Measured labels | Median | RMSE | P95 | P99 | Max |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in result["folds"]+[dict(held_out_capture="Pooled",test=result["pooled"])]:
        m=row["test"]
        lines.append(f"| {row['held_out_capture']} | {m['count']} | {m['p50']:.2f} | {m['position_rmse']:.2f} | {m['p95']:.2f} | {m['p99']:.2f} | {m['max']:.2f} |")
    de=np.linalg.norm(domain-truth,axis=1)
    ok=np.linalg.norm(older-truth,axis=1)
    bm=evaluate(older,truth)
    lines.extend(["","Errors are in meters. The longest capture contributes 230 of the 352 evaluated labels.",
                  f"The previously evaluated compact fingerprint had a {bm['p50']:.2f} m pooled median and {bm['p95']:.2f} m P95. Conditional simulation calibration produced the smaller error at {int(sum(de<ok))} of the 352 positions. The field archive covers one outing.","",
                  "The NPZ contains epochs, capture labels, RTK XY, and the two-seed mean XY prediction. Per-fold outputs also contain per-seed predictions and learned checkpoints. The metrics JSON records training capture names, measured and interpolated counts, and raw-frame checks."])
    (OUT/"whole-capture-summary.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
