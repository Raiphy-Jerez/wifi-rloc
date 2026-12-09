"""Compare RF-derived speed with fixed training-set walking speed on spatial and later-walk fixes."""
import json
import numpy as np
from scipy.stats import spearmanr
from host_overlap_flow import OUT,load
from host_sim_metric import FIELD


def main():
    result={}
    for tag in ("spatial","chronology"):
        t,role,xy,z,vel,_=load(tag=="chronology")
        tr=np.flatnonzero(role=="train");te=np.flatnonzero(role=="test")
        with np.load(OUT/(tag+"-predictions.npz")) as f: predicted=f["speed"]
        speed=np.linalg.norm(vel,axis=1)
        vv=speed[tr]
        med=vv[vv>=.25].mean()
        y=speed[te]
        ref=dict(all_training=float(vv.mean()),training_moving=float(med),one_mps=1.)
        metrics={a:float(np.sqrt(np.mean((v-y)**2))) for a,v in ref.items()}
        rf=float(np.sqrt(np.mean((predicted-y)**2)))
        result[tag]=dict(training_count=len(tr),training_moving_count=int((vv>=.25).sum()),held=len(te),held_moving=int((y>=.25).sum()),
                         training_speeds_mps=ref,rmse_mps=metrics,rf_rmse_mps=rf,
                         rf_speed_rank_correlation=float(spearmanr(predicted,y).statistic))
    (FIELD/"host-overlap-flow/moving-speed-control.json").write_text(json.dumps(result,indent=2))
    print(result)
if __name__=="__main__":main()
