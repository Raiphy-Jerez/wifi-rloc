"""Training-only repeat-visit RF diagnostic with RSSI-matched controls."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist
from host_sim_metric import Encoder, FIELD, OUT as SIM, packet_features, geometry, SEEDS, K
from host_spectral import packet_features as spectral, summarize


OUT=FIELD/"host-repeat-site"


def training():
    with (FIELD/"spatial-split.csv").open() as stream:
        labels={int(r["elapsed_us"]):[float(r["x_m"]),float(r["y_m"])] for r in csv.DictReader(stream) if r["role"]=="train"}
    rows=[]
    for cap,path in enumerate(json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]):
        with np.load(path) as d:
            ts=d["elapsed_us"]
            anchors=geometry(d)
            order=np.argsort(anchors[:,1])
            order=np.r_[order[:2][np.argsort(anchors[order[:2],0])],order[2:][np.argsort(anchors[order[2:],0])]]
            for i,t in enumerate(ts):
                if int(t) not in labels:continue
                s=i
                while s>0 and i-s+1<40 and ts[s]-ts[s-1]==25000:s-=1
                take=slice(s,i+1)
                # Load once per capture then index below.
                rows.append((cap,path,t,take,labels[int(t)],order,anchors[order]))
    return rows


def describe(rows):
    xs=[];rs=[];sh=[];corr=[];sites=[]
    for path in dict.fromkeys(r[1] for r in rows):
        group=[r for r in rows if r[1]==path]
        with np.load(path) as d:
            raw=d["raw"][:,:4]
            length=d["length"][:,:4]
            seen=d["mask"][:,:4]
            signal=np.rint(d["meta"][:,:4,0]*100)
            ch=d["channel"]
            data=dict(raw=raw,length=length,mask=seen,channel=ch,meta=d["meta"])
        for _,_,_,w,_,order,site in group:
            inp={k:v[w] for k,v in data.items()}
            vec,_=packet_features(inp)
            padded=np.zeros((40,4,vec.shape[-1]),np.float32)
            padded[-len(vec):]=vec[:,order]
            xs.append(padded)
            sites.append(site)
            rs.append(np.nanmedian(np.where(seen[w],signal[w],np.nan),axis=0))
            f=spectral(raw[w],length[w])
            profile=summarize(f,seen[w],signal[w],ch[w])
            sh.append(profile["shape"].ravel())
            corr.append(profile["corr"].ravel())
    X=torch.tensor(np.stack(xs))
    S=torch.tensor(np.stack(sites),dtype=torch.float32)
    embeds=[[],[]]
    for j,tag in enumerate(("sim_only","field_fit")):
        parts=[]
        for seed in SEEDS:
            model=Encoder()
            file=SIM/(f"synthetic-seed-{seed}.pt" if j==0 else f"synthetic-{seed}.pt")
            model.load_state_dict(torch.load(file,weights_only=True))
            with torch.no_grad():
                y=np.concatenate([model(X[i:i+64],S[i:i+64])[2].flatten(1).numpy() for i in range(0,len(X),64)])
            parts.append(y)
        embeds[j]=np.concatenate(parts,axis=1)
    def dist(v):
        v=np.asarray(v)
        q=np.percentile(v,[10,90],axis=0)
        z=np.clip((v-np.median(v,axis=0))/np.maximum((q[1]-q[0])/2.563,.04),-6,6)
        return cdist(z,z)/np.sqrt(v.shape[1])
    return cdist(rs,rs)/2,dict(spectral_magnitudes=dist(sh),spectral_correlations=dist(corr),
                               synthetic_only_embedding=dist(embeds[0]),field_fit_embedding=dist(embeds[1]))


def main():
    torch.set_num_threads(1)
    rows=training()
    ts=np.asarray([r[2] for r in rows])
    xy=np.asarray([r[4] for r in rows])
    cap=np.asarray([r[0] for r in rows])
    assert len(ts)==278
    rssi,metrics=describe(rows)
    dx=cdist(xy,xy)
    records=[]
    for radius in (.7,1.):
        events=[]
        for i,j in zip(*np.triu((dx<=radius)&(cap[:,None]==cap)&(abs(ts[:,None]-ts)>=10e6),1).nonzero()):
            depart=(np.arange(len(ts))>i)&(np.arange(len(ts))<j)&(dx[i]>2.)&(cap==cap[i])
            if not depart.any():continue
            # Match the RF separation of the positive pair to a physically distant comparator in the same file.
            candidates=np.flatnonzero((dx[i]>5)&(cap==cap[i])&(abs(ts-ts[i])>=10e6)&(abs(ts-ts[j])>=10e6))
            if not len(candidates):continue
            delta=abs(rssi[i,candidates]-rssi[i,j])
            k=candidates[np.argmin(delta)]
            if delta.min()>.75:continue
            events.append((i,j,k))
        # Select at most one triplet per 2-m cell; choose smallest spatial revisit offset.
        # Avoid reusing any measured endpoint from a selected prior triplet.
        selected=[];cells=set();used=set()
        for i,j,k in sorted(events,key=lambda e:(dx[e[0],e[1]],abs(rssi[e[0],e[1]]-rssi[e[0],e[2]]),ts[e[0]])):
            cell=tuple(np.floor(xy[i]/2).astype(int))
            if cell in cells or {i,j,k}&used:continue
            selected.append((i,j,k));cells.add(cell);used.update((i,j,k))
        selected=np.array(selected,dtype=int).reshape(-1,3)
        if not len(selected):
            records.append(dict(radius=radius,events=len(events),selected=0));continue
        i,j,k=selected.T
        entries=dict(radius=radius,eligible_triplets=len(events),cells=len(cells),selected=len(i),
                     unique_captures=int(len(np.unique(cap[i]))),closest_return_median_m=float(np.median(dx[i,j])),
                     distant_control_median_m=float(np.median(dx[i,k])),median_visit_gap_s=float(np.median(abs(ts[i]-ts[j]))/1e6),
                     median_RSSI_rms_gain_difference_dB=float(np.median(abs(rssi[i,j]-rssi[i,k]))),
                     max_RSSI_match_gap_dB=float(np.max(abs(rssi[i,j]-rssi[i,k]))),results={})
        for name,D in metrics.items():
            wins=int(np.sum(D[i,j]<D[i,k]))
            entries["results"][name]=dict(wins=wins,total=len(i),paired_win_rate=wins/len(i),
                median_revisit_feature_distance=float(np.median(D[i,j])),median_control_feature_distance=float(np.median(D[i,k])))
        records.append(entries)
        with (OUT/f"triplets-{radius}.csv").open("w") as stream:
            w=csv.writer(stream);w.writerow(["cell_x","cell_y","capture","query_us","return_us","far_us","return_m","far_m",
                "return_rssi_rmse_db","far_rssi_rmse_db",*metrics])
            for a,b,c in selected:
                w.writerow([*np.floor(xy[a]/2).astype(int),int(cap[a]),ts[a],ts[b],ts[c],dx[a,b],dx[a,c],rssi[a,b],rssi[a,c],
                           *[int(D[a,b]<D[a,c]) for D in metrics.values()]])
    (OUT/"results.json").write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=2))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    main()
