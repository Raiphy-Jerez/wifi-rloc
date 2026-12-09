"""Summarize the preselected estimators and paired within-outing results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = (Path.cwd() / "analysis")
DATA = Path.cwd() / "spatial"
def main():
    # Fix the candidate naming and use the actual frozen predictions.
    specs = (("Previous 1 s fingerprint","combined-history/predictions.npz"),
             ("Learned packet features","host-metric/predictions.npz"),
             ("Synthetic-pretrained packet model","host-sim-metric/synthetic-spatial-predictions.npz"),
             ("Regional calibration","host-domain/spatial-predictions.npz"),
             ("Reference comparisons","host-ordinal/spatial.npz"),
             ("Further-trained comparisons","host-motion-experts/spatial.npz"),
             ("Conditioned on missed beacons","host-link-erasures/spatial.npz"))
    fig, (mapping,cdf) = plt.subplots(1,2,figsize=(10.6,4.55),layout="constrained")
    ids = None
    rows={}
    for i, (label,path) in enumerate(specs):
        with np.load(DATA/path) as saved:
            e,p,xy=saved["epochs"],saved["pred"],saved["truth"]
        if ids is not None:
            np.testing.assert_array_equal(e,ids)
        if i:
            np.testing.assert_allclose(xy, reference, atol=1e-5)
        reference=xy.copy()
        ids=e
        d=np.linalg.norm(p-xy,axis=1)
        rows[label]=dict(count=len(d),p50=float(np.median(d)),p95=float(np.quantile(d,.95)),p99=float(np.quantile(d,.99)),maximum=float(max(d)),within_1m=int(sum(d<=1)))
        cdf.step(np.r_[0,np.sort(d)],np.arange(len(d)+1)/len(d),where="post",label=label)
        if i==len(specs)-1:
            for a,b in zip(xy,p):
                mapping.plot([a[0],b[0]],[a[1],b[1]],lw=.8,color="#a7b4bd")
            mapping.scatter(*xy.T,label="RTK fix",s=25,color="#914362")
            mapping.scatter(*p.T,label="RF estimate",s=22,color="#197680",marker="x")
    geometry=np.array(json.loads((DATA/"layout.json").read_text())["anchors"])
    mapping.scatter(*geometry[:,:2].T,marker="^",s=55,color=["#266db5","#19844f","#b83343","#bd870a"])
    mapping.set(title="RF position on all 38 spatial fixes",xlabel="Site X (m)",ylabel="Site Y (m)",aspect="equal")
    cdf.axvline(1.,ls=":",color="#313e46")
    cdf.set(title="Matched 2-D position errors",xlabel="Horizontal error (m)",ylabel="Fraction of held-out fixes",ylim=(0,1.03))
    for ax in (mapping,cdf):
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(HERE/"host-iteration-errors.png",dpi=150)
    (HERE/"host-iteration-errors.json").write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":
    main()
