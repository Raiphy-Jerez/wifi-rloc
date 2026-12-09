"""Field two-ray power spectrum fits with survey-only calibration."""
import json
from functools import lru_cache
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from combined_history import ROOT, load_sources, reference, transform, evaluate
from host_doppler import BASE, weights, solve_model, FRAME_US
from history_rf import NAMES

OUT=ROOT/"host-tworay"
C=299792458.
K=np.r_[np.arange(-26,-1),np.arange(2,27)]
STEP=312500.
FREQ=np.arange(-106,107)*STEP
DELAY_M=np.r_[np.arange(.025,3,.075),np.arange(3,41,.3)]
RANGE_M=np.arange(0,30.25,.25)


def packet_bands(raw,signals,mask,channels):
    """Scatter normalized CSI times packet power to absolute OFDM frequencies."""
    # Keep the exact 312.5 kHz carrier grid across the 5 MHz channel steps.
    h=raw[...,1:256:2].astype(np.float32)+1j*raw[...,:256:2].astype(np.float32)
    h=h.reshape(*h.shape[:-1],2,64)[...,K%64]
    subpower=np.maximum((abs(h)**2).mean(axis=-2),1.)
    rel=10*np.log10(subpower/subpower.mean(axis=-1,keepdims=True))
    shape=np.zeros((len(raw),4,len(FREQ)),np.float32)
    cover=np.zeros_like(shape)
    for ch in range(1,12):
        which=np.flatnonzero(channels==ch)
        # dB addition equals multiplication of relative bin power and packet RSSI power.
        ix=106+(ch-6)*16+K
        for a in range(4):
            present=which[mask[which,a]]
            shape[present[:,None],a,ix]=rel[present,a]+signals[present,a,None]
            cover[present[:,None],a,ix]=1
    return shape,cover


def spectra(paths,epochs):
    result={}
    for path in paths:
        with np.load(path) as d:
            t=d["elapsed_us"]; chans=d["channel"]; raw=d["raw"][:,:4,:256]
            mask=d["mask"][:,:4]; s=np.rint(d["meta"][:,:4,0]*100)
        num,den=packet_bands(raw,s,mask,chans)
        num=np.cumsum(num,axis=0,dtype=float); den=np.cumsum(den,axis=0,dtype=float)
        for i,time in enumerate(t):
            if time not in epochs:
                continue
            start=i
            while start>0 and i-start+1<40 and t[start]-t[start-1]==FRAME_US:
                start-=1
            n=num[i]-(num[start-1] if start else 0)
            d=den[i]-(den[start-1] if start else 0)
            result[time]=np.divide(n,d,out=np.full_like(n,np.nan),where=d>0)
    assert epochs==result.keys()
    return np.array([result[t] for t in sorted(epochs)])


def survey_mask(t,roles):
    survey=json.loads((ROOT/"survey-holds.json").read_text())
    survey_mask=np.zeros(len(t),bool)
    for hold in survey["holds"]:
        for _,a,b in hold["elapsed_spans_us"]:
            lo,hi = map(int, (a,b))
            survey_mask |= (t>=lo)&(t<hi)
    # Keep only actual surveyed labels. Interpolated duplicates could distort calibration.
    return survey_mask & roles


@lru_cache(maxsize=1)
def profiles():
    # P(f) = gain * (1 + rho^2 + 2*rho*cos(2*pi*(f-f0)*delta/c + phi)).
    # Center the logarithmic power to profile out packet/window gain.
    theta=2*np.pi*np.outer(DELAY_M,FREQ)/C
    shapes=[]
    for refl in (.25,.55,.8):
        for phi in np.arange(0,2*np.pi,2*np.pi/16):
            p=10*np.log10(1+refl**2+2*refl*np.cos(theta+phi))
            p-=p.mean(-1,keepdims=True)
            shapes.append(p)
    return np.array(shapes,dtype=np.float32)


def inverse(spec):
    # A negligible number of end-carriers can be unobserved. Interpolate across
    # existing carriers, then score all templates on the common occupied band.
    shape=spec.copy()
    for row in shape.reshape(-1,len(FREQ)):
        good=np.isfinite(row)
        assert good.any()
        row[~good]=np.interp(FREQ[~good],FREQ[good],row[good])
    mean=shape.mean(-1)
    shape-=mean[:,:,None]
    templates=profiles().reshape(-1,len(FREQ))
    dot=(shape.reshape(-1,len(FREQ)).astype(np.float32)@templates.T)/len(FREQ)
    norm=np.mean(shape**2,axis=-1)
    cost=norm[:,:,None]-2*dot.reshape(*shape.shape[:2],-1)+np.mean(templates**2,axis=-1)
    cost=cost.reshape(len(shape),4,-1,len(DELAY_M)).min(axis=2)
    return np.maximum(cost,0),mean


def likelihood(spec,xy,train_survey,anchors):
    # Only training survey RF contributes to the per-anchor spectral response.
    center=np.nanmean(spec,axis=-1,keepdims=True)
    bias=np.nanmedian((spec-center)[train_survey],axis=0)
    bias=np.nan_to_num(bias)
    dist=cdist(xy,anchors)
    L,rssi=inverse(spec-bias[None,:,:])
    h_candidates=np.array([.4,.65,.9,1.2,1.5,2.0])
    score=[]
    for h in h_candidates:
        # Equal effective antenna heights parameterize the unmeasured ground geometry.
        excess=np.hypot(dist[train_survey],2*h)-dist[train_survey]
        loss=[np.interp(e,DELAY_M,curve) for e,curve in zip(excess.ravel(),L[train_survey].reshape(-1,len(DELAY_M)))]
        score.append(float(np.mean(loss)))
    h=h_candidates[np.argmin(score)]
    de=np.hypot(RANGE_M,2*h)-RANGE_M
    outputs=[]
    diag=[]
    for a in range(4):
        aug=np.stack([np.interp(de,DELAY_M,curve) for curve in L[:,a]])
        fit=aug.min(-1)
        margin=np.ptp(aug,axis=-1)
        historical=dist[train_survey,a]
        dB=rssi[train_survey,a]
        x=np.log10(np.maximum(historical,1))
        slope,b=np.polyfit(x,dB,1)
        slope=np.clip(slope,-50,-8)
        b=np.median(dB-slope*x)
        resid=np.maximum(3,np.median(np.abs(dB-(b+slope*x)))*1.4826)
        path=(rssi[:,a,None]-(b+slope*np.log10(np.maximum(RANGE_M,1))))**2/resid**2
        profile=aug-fit[:,None]
        # Temperature from scatter observed in survey windows only (dB squared).
        temp=np.clip(np.median(margin[train_survey]),.25,4.)
        rweights=np.exp(-.5*np.clip(profile/temp,0,50))
        pdf=rweights*np.exp(-.5*(path-path.min(-1,keepdims=True)))
        stats=lambda w:(w@RANGE_M)/w.sum(-1)
        gain=np.maximum(0,np.nanvar(spec[:,a]-bias[a],axis=-1)-L[:,a].min(-1))
        unconstrained=DELAY_M[np.argmin(L[:,a],axis=-1)]
        cols=np.stack([stats(rweights),stats(pdf),fit,margin,unconstrained,gain],axis=1)
        outputs.append(cols)
        diag.append(dict(anchor=NAMES[a],rssi_slope_db_decade=slope,survey_median_abs_rssi_misfit_db=float(np.median(abs(dB-b-slope*x))),
                         survey_fringe_m=float(np.median(unconstrained[train_survey])),
                         survey_ref_path_excess_m=float(np.median(np.hypot(historical,2*h)-historical)),
                         median_fringe_resid_db=float(np.median(np.sqrt(fit[train_survey]))),
                         survey_median_range_score_span_db2=float(np.median(margin[train_survey]))))
    obs=np.stack(outputs,axis=1)
    return {"range":obs[:,:,:2].reshape(len(spec),-1),"fit":obs[:,:,2:].reshape(len(spec),-1)},dict(
        effective_antenna_height_m=float(h),survey_rows=int(train_survey.sum()),height_candidates_m=h_candidates.tolist(),
        survey_height_mse_db2=score,per_anchor=diag,bandwidth_hz=float(np.ptp(FREQ)),
        inverse_bandwidth_ns=1e9/np.ptp(FREQ),path_excess_at_one_spectral_cycle_m=C/np.ptp(FREQ))


def main():
    OUT.mkdir(exist_ok=True)
    rows,targets,audit=load_sources()
    epochs=np.array([r[0] for r in rows]); roles=np.array([r[1] for r in rows])
    train,val,test=[np.flatnonzero(roles==role) for role in ("train","validation","test")]
    survey=survey_mask(epochs,(roles=="train")&~np.array([r[2] for r in rows]))
    y=np.stack([targets[t] if t in targets else [np.nan]*2 for t in epochs])
    coords=np.array(json.loads((ROOT/"layout.json").read_text())["anchors"])[:,:2]
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    obs=spectra(paths,set(epochs))
    dynamic,diag=likelihood(obs,y,survey,coords)
    d={}
    for key in list(BASE)+list(dynamic):
        z=np.array([r[3][key] for r in rows]) if key in BASE else dynamic[key]
        center=np.median(z[train],axis=0)
        q=np.percentile(z[train],[10,90],axis=0)
        scale=np.maximum((q[1]-q[0])/2.56,{"shape":.025,"range":.1,"fit":.1}.get(key,1.))
        if key=="signal":
            center,scale=0.,5.
        v=transform(z,center,scale,key)
        d[key]=cdist(v,v[train],"sqeuclidean")
    xy=y[train]; valxy=reference(epochs[val],"validation"); reg=weights(xy,[rows[i] for i in train])
    measured=[i for i in train if not rows[i][2] and not survey[i]]
    ranges=cdist(y[measured],coords)
    diag["out_of_survey_training_range_spearman"]={
        color:float(spearmanr(dynamic["range"][measured,2*a],ranges[:,a]).statistic)
        for a,color in enumerate(NAMES)}
    options={"static":[BASE],"ray":[{"range":1.,"fit":.25}],
            "combined":[dict(BASE,range=w,fit=w*.25) for w in (.05,.2,.6)]}
    chosen={}
    for family,variants in options.items():
        best=None
        for mix in variants:
            dist=sum(d[k]*w for k,w in mix.items())
            for width in (.8,1.25,1.7):
                for ridge in (.015,.07,.25):
                    p=solve_model(dist,xy,reg,width,ridge,train)
                    m=evaluate(p[val],valxy)
                    if best is None or m["selection_score"]<best[0]:
                        best=(m["selection_score"],dict(mix=mix,width=width,ridge=ridge,val=m),p)
        chosen[family]=best
    selection={name:q[1] for name,q in chosen.items()}
    (OUT/"selection.json").write_text(json.dumps(dict(families=selection,audit=audit,survey_calibration=diag),indent=2))
    truth=reference(epochs[test],"test")
    output=dict(epochs=epochs[test],truth=truth,val_epochs=epochs[val],val_truth=valxy)
    stats={}
    for name,q in chosen.items():
        stats[name]=evaluate(q[2][test],truth)
        output[name]=q[2][test]
        output["val_"+name]=q[2][val]
    np.savez_compressed(OUT/"predictions.npz",**output)
    (OUT/"metrics.json").write_text(json.dumps(stats,indent=2))
    print(diag,stats)

if __name__=="__main__":
    main()
