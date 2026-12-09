"""Display speed-dependent localization error after inference on all measured test fixes."""
from pathlib import Path
import json
import numpy as np
from matplotlib import use
use("Agg")
import matplotlib.pyplot as plt

HERE=(Path.cwd() / "analysis")
EXP=Path.cwd()
SITE=EXP/"spatial"


def main():
    files=json.loads((SITE/"field-splits.json").read_text())["splits"]["all"]
    speed={}
    for path in files:
        with np.load(path) as a:
            t=a["elapsed_us"];v=a["target"][:,2:4]
        speed.update({int(ts):float(np.linalg.norm(vel)) for ts,vel in zip(t,v) if np.isfinite(vel).all()})
    result={}
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.6),sharex=True,sharey=True,layout="constrained")
    for ax,tag,label in zip(axes,("spatial","chrono"),("38 reserved fixes","59 later walk fixes")):
        with np.load(SITE/"host-stable-subspace"/(tag+".npz")) as a:
            t,y,p=a["epochs"],a["truth"],a["pred"]
        err=np.linalg.norm(p-y,axis=1)
        sp=np.array([speed[int(k)] for k in t])
        ax.scatter(sp,err,alpha=.66,s=25,color="#1b6573")
        rs=[]
        for lo,hi in ((0,.25),(.25,.75),(.75,1.25),(1.25,2.5),(2.5,np.inf)):
            e=err[(sp>=lo)&(sp<hi)]
            if not len(e):continue
            x=sp[(sp>=lo)&(sp<hi)].mean()
            ax.plot(x,np.median(e),marker="_",markersize=21,markeredgewidth=3,color="#bc632e")
            rs.append(dict(speed_min=lo,speed_max=float(hi) if np.isfinite(hi) else None,n=len(e),median=float(np.median(e)),p95=float(np.quantile(e,.95))))
        ax.set_title(label);ax.set_xlabel("RTK speed at observation (m/s)");ax.grid(alpha=.15)
        result[tag]=rs
    axes[0].set_ylabel("RF horizontal error (m)")
    fig.savefig(HERE/"position-error-speed.png",dpi=160)
    (HERE/"position-error-speed.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__": main()
