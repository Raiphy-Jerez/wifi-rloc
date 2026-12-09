"""Render ordinal location-density learning curves and measured subset variation."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT=Path.cwd()/"spatial/host-learning-curve"
j=json.loads((OUT/"summary.json").read_text())["summary"]
fig,axes=plt.subplots(1,3,figsize=(12.4,4.1),layout="constrained",sharex=True,sharey=True)
for ax,(split,title) in zip(axes,[("spatial_validation","Validation locations (29)"),
                                  ("spatial_test","Reserved locations (38)"),
                                  ("temporal_test","Later walk (59)")]):
    rows=[r for r in j if r["split"]==split]
    xs=np.array([r["fraction"]*100 for r in rows])
    for k,name,color in [("p50","Median","#275682"),("p95","P95","#a05c17")]:
        values=[r["metrics"][k] for r in rows]
        y=[v["median"] for v in values]
        ax.fill_between(xs,[v["min"] for v in values],[v["max"] for v in values],color=color,alpha=.15)
        ax.plot(xs,y,marker="o",color=color,label=name)
    ax.set_title(title)
    ax.set_xticks(xs);ax.set_xlabel("Training cells retained (%)");ax.grid(alpha=.2)
axes[0].set_ylabel("2-D position error (m)");axes[0].legend(frameon=False)
fig.suptitle("Ordinal model learning curve | four nested selections of training cells",fontsize=14)
fig.savefig(OUT/"learning-curve.png",dpi=170)
