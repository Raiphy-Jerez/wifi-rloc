"""Report the validation-selected dense-only challenger, including the chronological refit."""
import json
import numpy as np
import torch
from host_dense_epochs import OUT,BASE,ORD,SEEDS,assemble,compare,predict,inputs,report,refs,Compare

def main():
    torch.set_num_threads(2)
    config=json.loads((OUT/"selection.json").read_text())
    choice = min((m for m in config["choices"] if m!="none"),
                 key=lambda m:config["choices"][m]["median_tail_score"])
    report_all={}
    for tag in ("spatial","chrono"):
        ds,interval,order,curve,audit=assemble(tag=="chrono")
        orig=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"]);x=inputs(ds,orig)
        test=np.flatnonzero(ds["role"]=="test")
        if tag=="spatial":
            y=ds["xy"][orig].numpy()
            w,_,_=refs(y,ds["t"][orig]);nets=[]
            for seed in SEEDS:
                net=Compare(x.shape[1])
                net.load_state_dict(torch.load(OUT/f"{tag}-{choice}-{seed}.pt",weights_only=True))
                nets.append(net)
            model=nets,orig,y,w
        else:
            model,detail=compare(ds,interval,order,curve,choice,x,tag);audit.update(detail)
        with np.load(BASE/f"{tag}-predictions.npz") as baseline:
            np.testing.assert_array_equal(baseline["epochs"],ds["t"][test])
            pred=.75*predict(model,x,test)+.25*baseline["pred"]
        truth=ds["xy"][test].numpy()
        np.savez_compressed(OUT/f"{tag}-dense-only.npz",epochs=ds["t"][test],truth=truth,pred=pred)
        report_all[tag]=dict(test=report(pred,truth),audit=audit)
    (OUT/"dense-only.json").write_text(json.dumps(dict(method=choice,results=report_all),indent=2))
    print(choice,report_all)
if __name__=="__main__":main()
