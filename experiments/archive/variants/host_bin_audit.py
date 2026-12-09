"""Inspect signed IQ packet storage and OFDM bin support in RF captures and pretraining."""
import json
from collections import Counter
from pathlib import Path

import numpy as np


BASE=Path.cwd()
OUT=BASE/"spatial/host-bin-audit"
K=np.r_[np.arange(32),np.arange(-32,0)]
VALID=np.stack([(abs(K)<=v)&(K!=0) for v in (26,28)])
CORE=np.r_[np.arange(-25,-1),np.arange(2,26)]%64


class Accumulator:
    def __init__(self):
        self.n=0
        self.invalid=0
        self.saturation=0
        self.active_zeros=0
        self.active_count=0
        self.off=0
        self.occupancy=np.zeros((11,2,64),int)
        self.by_channel=np.zeros(11,int)
        self.features=[]
    def add(self,raw,first_bad,channel):
        z=raw[...,1:256:2].astype("f")+1j*raw[...,:256:2].astype("f")
        z=z.reshape(-1,2,64)
        self.n+=len(z)
        self.invalid+=int(np.sum(first_bad))
        available=np.broadcast_to(VALID,z.shape).copy()
        available[first_bad,0,:2]=False
        nz=z!=0
        invalid=~np.broadcast_to(VALID,z.shape).copy()
        invalid[first_bad,0,:2]=False
        self.off+=int(np.sum(invalid&nz))
        self.active_zeros+=int(np.sum(available&~nz)); self.active_count+=int(np.sum(available))
        self.saturation+=int(np.sum(available & ((abs(z.real)>=127)|(abs(z.imag)>=127))))
        nz[first_bad,0,:2]=False
        for ch in range(1,12):
            m=channel==ch
            self.occupancy[ch-1]+=nz[m].sum(0)
            self.by_channel[ch-1]+=np.sum(m)
        common=z[...,CORE]
        power=np.mean(abs(common)**2,axis=-1)
        ratio=np.sqrt(power[:,1]/np.maximum(power[:,0],1e-6))
        coherence=abs((common[:,1]*common[:,0].conj()).sum(-1))/np.maximum(np.sqrt(np.prod(power,axis=1))*len(CORE),1e-6)
        # Curvature on consecutive, ordered active subcarriers only. Reporting total
        # roughness after normalizing LTF gain; no deliberately fitted spatial model.
        left=z[...,np.arange(2,25)]
        mid=z[...,np.arange(3,26)]
        right=z[...,np.arange(4,27)]
        scale=np.maximum(np.sqrt(power),1)
        rough=np.mean(abs(left-2*mid+right),axis=-1)/scale
        self.features.append(np.column_stack([ratio,coherence,rough]))
    def finish(self):
        all_features=np.concatenate(self.features)
        layouts={}
        score=np.zeros((11,2,64),dtype=float)
        for ch in range(11):
            presence=self.occupancy[ch]/max(int(self.by_channel[ch]),1)
            empirical=presence>.5
            for b in range(2):
                score[ch,b]=[np.count_nonzero(np.roll(VALID[b],i)^empirical[b]) for i in range(64)]
            layouts[ch+1]=[np.flatnonzero(mask).tolist() for mask in empirical]
        ordered=np.sort(score,axis=-1)
        return dict(packets=self.n,invalid_first_word=self.invalid,active_zero_fraction=self.active_zeros/self.active_count,
                    guard_nonzero_total=self.off,active_int8_rail_fraction=self.saturation/self.active_count,
                    counts_by_channel=self.by_channel.tolist(),observed_active_array_indices_by_channel=layouts,
                    best_circular_shift_per_channel_and_field=np.argmin(score,axis=-1).tolist(),
                    max_discrepant_bins_at_zero_shift=int(np.max(score[...,0])),
                    minimum_discrepant_bins_for_runnerup_shift=int(np.min(ordered[...,1])),
                    distributions_p10_p50_p90={name:np.quantile(all_features[:,i],[.1,.5,.9]).tolist()
                       for i,name in enumerate(["gain_ratio_ht_over_legacy","crossfield_complex_coherence",
                                                  "legacy_normalized_roughness","ht_normalized_roughness"])})


def main():
    field=Accumulator()
    for path in sorted((BASE/"spatial/field-blocks").glob("*/episode.npz")):
        with np.load(path) as data:
            use = data["mask"][:, :4] & (data["length"][:, :4] == 256)
            raw = data["raw"][:, :4, :256][use]
            invalid = data["meta"][:, :4, 22][use].astype(bool)
            channels = np.broadcast_to(data["channel"][:, None], use.shape)[use]
            if len(raw):
                field.add(raw, invalid, channels)
    sim=Accumulator()
    for f in json.loads((BASE/"synthetic-splits.json").read_text())["splits"]["train"]:
        with np.load(f) as d:
            use=d["mask"]
            meta=d["meta"][use]
            raw=d["raw"][use]
            assert np.all(d["length"][use]==256)
            sim.add(raw,meta[:,22].astype(bool),np.rint(meta[:,2]*5+6).astype(int))
    result=dict(field=field.finish(),
                simulator_training=sim.finish(),sdk_reference="https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32s3/api-guides/wifi.html#wi-fi-channel-state-information",
                model_parser="common/rf_features/features.py")
    OUT.mkdir(exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    for k in ("field","simulator_training"):
        print(k,{key:v for key,v in result[k].items() if key!="observed_active_array_indices_by_channel"})


if __name__=="__main__":main()
