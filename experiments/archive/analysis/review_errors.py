"""Inspect paired position errors inside and outside the surveyed anchor polygon."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

DEST=(Path.cwd() / "analysis")
SITE=Path.cwd() / "spatial"
def main():
    area=np.array(json.loads((SITE/"layout.json").read_text())["anchors"])[:,:2]
    hull=ConvexHull(area)
    outline=area[np.r_[hull.vertices,hull.vertices[:1]]]
    fig,axes=plt.subplots(1,2,figsize=(10.6,5.2),layout="constrained",sharex=True,sharey=True)
    audit={}
    for ax,split,label in zip(axes,("spatial","chrono"),("38 reserved fixes","59 later walking fixes")):
        with np.load(SITE/"host-domain"/(split+"-predictions.npz")) as d:
            p,xy=d["pred"],d["truth"]
        inside=np.max(xy@hull.equations[:,:2].T+hull.equations[:,2],axis=1)<=0
        err=np.linalg.norm(xy-p,axis=1)
        stats={}
        for k,which in (("inside",inside),("outside",~inside)):
            e=err[which]
            stats[k]=dict(n=len(e),median_m=float(np.median(e)),p95_m=float(np.percentile(e,95)),max_m=float(e.max()))
        audit[split]=stats
        ax.plot(*outline.T,color="#859197",linestyle="--",linewidth=1.)
        ax.add_collection(LineCollection(np.stack((xy,p),axis=1),linewidths=.85,color="#578292",alpha=.53))
        if split=="chrono":
            ax.plot(*xy.T,lw=1.,color="#48545b",alpha=.65,label="Walk")
        ax.scatter(*p.T,s=15,marker="x",color="#0e6771",label="RF estimate")
        ax.scatter(*xy.T,s=20,c=err,cmap="inferno",vmin=0,vmax=9,label="RTK fix")
        ax.scatter(*area.T,s=54,marker="^",color=("#2677ba","#168a4a","#b52c3d","#c49517"))
        ax.set(title=label,xlabel="Site X (m)",aspect="equal",xlim=(-4,24),ylim=(-4,23))
        ax.legend(loc="lower right",fontsize=8)
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Site Y (m)")
    fig.colorbar(axes[0].collections[-2],ax=list(axes),label="Error at RTK fix (m)",shrink=.75)
    fig.savefig(DEST/"host-model-walk.png",dpi=150)
    (DEST/"host-model-walk.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit)
if __name__=="__main__": main()
