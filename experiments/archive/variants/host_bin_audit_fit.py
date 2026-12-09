"""Evaluate measured inter-LTF gain and spectral noise mismatch with fixed training."""
import json
import numpy as np
import torch
import host_sim_metric as pipe
from host_bin_audit import OUT

RAW_FEATURES=pipe.packet_features


def corrected(data, smooth=False):
    raw=data["raw"][:,:4,:256]
    h=(raw[...,1::2].astype(np.float32)+1j*raw[...,::2].astype(np.float32)).reshape(*raw.shape[:2],2,64)
    core=np.r_[np.arange(-25,-1),np.arange(2,26)]%64
    power=(abs(h[...,core])**2).mean(-1)
    scale=np.maximum(power,1e-5)**.5
    target=np.sqrt(scale[...,0]*scale[...,1])
    h=h*(target[...,None]/scale)[...,None]
    if smooth:
        # External sensitivity analysis only. Filter each signed sub-band separately, leaving DC
        # and guard bins untouched. Physical packets retained their unsmoothed original CSI.
        for field,edge in enumerate([26,28]):
            for ks in [np.arange(-edge,0)%64, np.arange(1,edge+1)]:
                bins=h[...,field,ks]
                h[...,field,ks[1:-1]]=.25*bins[...,:-2]+.5*bins[...,1:-1]+.25*bins[...,2:]
    h=h.reshape(*raw.shape[:2],128)
    replace=dict(raw=np.stack((h.imag,h.real),axis=-1).reshape(raw.shape),meta=data["meta"],
                 length=data["length"],mask=data["mask"],channel=data["channel"])
    return RAW_FEATURES(replace)


def main():
    torch.set_num_threads(2)
    reports={}
    for method in ["gain", "gain_and_smooth"]:
        pipe.packet_features=lambda d:corrected(d,smooth=method=="gain_and_smooth")
        for name,chrono in (("spatial",False),("chronology",True)):
            d=pipe.prepared(chrono=chrono)
            estimates=[];refs=[];truth=None
            for seed in pipe.SEEDS:
                cfg=json.loads((pipe.OUT/f"synthetic-{seed}-selection.json").read_text())
                net=pipe.Encoder()
                net.load_state_dict(torch.load(pipe.OUT/f"synthetic-seed-{seed}.pt",weights_only=True))
                torch.manual_seed(seed)
                epochs=int(cfg["epoch"])
                _,_,_,_,_,pred=pipe.fit_field(net,d,[epochs],seed,chrono,cfg["method"])
                ix=np.flatnonzero(d["role"]=="test")
                with np.load(pipe.OUT/f"synthetic-{seed}-{'chrono' if chrono else 'spatial'}.npz") as raw:
                    np.testing.assert_array_equal(raw["epochs"],d["t"][ix])
                    np.testing.assert_allclose(raw["truth"],d["xy"][ix].numpy())
                    refs.append(raw["pred"])
                    truth=raw["truth"]
                estimates.append(pred)
            avg=np.mean(estimates,axis=0)
            ref=np.mean(refs,axis=0)
            reports.setdefault(name,{})[method]=pipe.evaluate(avg,truth)
            reports[name]["original"]=pipe.evaluate(ref,truth)
            np.savez_compressed(OUT/f"{method}-{name}.npz",epochs=d["t"][ix],truth=truth,pred=avg,original=ref)
    (OUT/"sensitivity.json").write_text(json.dumps(reports,indent=2))
    print(json.dumps(reports))


if __name__=="__main__":main()
