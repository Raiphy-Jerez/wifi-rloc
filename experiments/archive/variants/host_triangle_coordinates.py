"""Estimate signed barycentric coordinates against well-conditioned surveyed RF triangles."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist

from host_ordinal import Compare, SEEDS, inputs, report
from host_sim_metric import FIELD, prepared

OUT = FIELD / 'host-triangle-coordinates'


def triangle_bank(xy, t, rng):
    cells, inv, n = np.unique(np.floor(xy / 2), axis=0, return_inverse=True, return_counts=True)
    weights = 1 / n[inv]; weights /= weights.sum()
    k = rng.choice(len(xy), (12000, 3), p=weights)
    points = xy[k]
    sides = points - np.roll(points, 1, axis=1)
    length = np.linalg.norm(sides, axis=-1)
    area2 = np.abs(sides[:, 0, 0] * sides[:, 1, 1] - sides[:, 0, 1] * sides[:, 1, 0])
    # Minimum altitude guards conditioning of the barycentric inverse.
    keep = ((length.min(1) >= 2.) & (area2 / np.maximum(length.max(1), .01) > 1.8)
            & (np.abs(t[k] - np.roll(t[k], 1, axis=1)).min(1) >= 1.05e6))
    return k[keep], weights


class Triangle(nn.Module):
    def __init__(self, n, weight_file):
        super().__init__()
        compare = Compare(n)
        compare.load_state_dict(torch.load(weight_file, weights_only=True))
        self.encode = compare.single
        self.vertex = nn.Sequential(nn.Linear(98, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.decode = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2))

    def read(self, q, support, points):
        center = points.mean(1, keepdim=True)
        delta = points - center
        radius = delta.square().sum(-1).mean(1).clamp_min(1).sqrt()
        diff = q[:, None] - support
        context = self.vertex(torch.cat((diff, abs(diff), support, delta/radius[:, None, None]), dim=-1))
        raw = self.decode(torch.cat((context, context.mean(1, keepdim=True).expand_as(context)), -1))
        coeff = raw[:, :, 0] - raw[:, :, 0].mean(1, keepdim=True) + 1/3
        pos = (coeff[:, :, None] * points).sum(1)
        scatter = .5 + F.softplus(raw[:, :, 1].mean(1))
        return pos, scatter, coeff


def decode(model, x, tr, test, points, refs):
    with torch.inference_mode():
        z = model.encode(x)
        support = z[tr[refs]]
        site = points[refs]
        results = []
        for i in test:
            pos, sc, _ = model.read(z[i].expand(len(refs), -1), support, site)
            # Iterate the weighted geometric median; long triangles can have large tail errors.
            mu = pos.median(0).values
            for _ in range(12):
                w = (pos - mu).norm(dim=1).clamp_min(.15).reciprocal() / sc.square()
                mu = (pos*w[:,None]).sum(0)/w.sum()
            results.append(mu.numpy())
        return np.asarray(results)


def fit(tag, d, tr, query, steps):
    x = inputs(d, tr); y = d['xy'][tr]; xy = y.numpy(); t = d['t'][tr]
    bank, w = triangle_bank(xy, t, np.random.default_rng(830))
    ref_dist = cdist(xy,xy)
    eligible = ((np.abs(t[:, None] - t) >= 1.05e6) & (ref_dist >= .65)
                & (np.floor(xy[:, None]/2) != np.floor(xy/2)).any(2))
    global_bank, local_bank = [], []
    for i in range(len(t)):
        ids = np.flatnonzero(eligible[i, bank].all(1)); global_bank.append(ids)
        # Favor triangles whose vertices are moderately close, with strictly train-only labels.
        distance = ref_dist[i, bank[ids]].mean(1)
        local_bank.append(ids[distance < np.quantile(distance, .25)])
    audit = dict(training=len(tr), triangles=len(bank), minimum_eligible=int(min(map(len, global_bank))))
    rng = np.random.default_rng(3103)
    eval_refs = bank[rng.choice(len(bank), min(512,len(bank)), replace=False)]
    preds = {s:[] for s in steps}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        model = Triangle(x.shape[1], FIELD/'host-motion-experts'/f'{tag}-{seed}-all.pt')
        opt = torch.optim.AdamW([dict(params=model.encode.parameters(),lr=.0002),
                                 dict(params=model.vertex.parameters()),dict(params=model.decode.parameters())],lr=.001)
        for step in range(1,max(steps)+1):
            i = rng.choice(len(t),192,p=w)
            ix = [rng.choice((local_bank if j%2 else global_bank)[qi]) for j,qi in enumerate(i)]
            refs = bank[ix]
            radio = x[tr[np.column_stack((i,refs))]]
            z = model.encode(radio + .04*torch.randn_like(radio))
            site = y[refs]; truth = y[i]
            pos, sigma, coeff = model.read(z[:,0],z[:,1:],site)
            # Barycentric ground truth is obtained by solving only on sufficiently broad triangles.
            m = (site[:,1:] - site[:,:1]).transpose(1,2)
            remaining = torch.linalg.solve(m, (truth-site[:,0]).unsqueeze(-1)).squeeze(-1)
            target = torch.cat((1-remaining.sum(1,keepdim=True),remaining),1)
            err = ((truth-pos).square().sum(1)+.02).sqrt()
            loss = (.25*err + torch.log(sigma) + torch.log1p((err/sigma).square())).mean()
            loss += .35 * F.smooth_l1_loss(coeff,target,beta=.18)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),4); opt.step()
            if step in steps:
                torch.save(model.state_dict(), OUT/f'{tag}-{seed}-{step}.pt')
                preds[step].append(decode(model,x,tr,query,y,eval_refs))
    return {k:np.mean(v,axis=0) for k,v in preds.items()}, audit


def main():
    OUT.mkdir(exist_ok=True); torch.set_num_threads(2)
    for tag in ('spatial','chronology'):
        d = prepared(chrono=tag=='chronology')
        tr = np.flatnonzero((d['role']=='train') & ~d['pseudo'])
        v,e = [np.flatnonzero(d['role']==role) for role in ('validation','test')]
        with np.load(FIELD/'host-motion-experts'/f'{tag}.npz') as f: base = dict(f)
        np.testing.assert_array_equal(d['t'][e], base['epochs'])
        query = np.r_[v,e] if tag=='spatial' else e
        steps = (220,640) if tag=='spatial' else (selected['steps'],)
        use,audit = fit(tag,d,tr,query,steps)
        if tag=='spatial':
            choices = []
            for step,values in use.items():
                for gain in (0.,.25,.5,.75,1.):
                    pred = (1-gain)*base['val_pred']+gain*values[:len(v)]
                    choices.append(dict(steps=step, gain=gain, validation=report(pred,base['val_truth'])))
            selected = min(choices,key=lambda c:c['validation']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=selected,choices=choices),indent=2)+'\n')
        raw = use[selected['steps']][-len(e):]; gain = selected['gain']
        pred = (1-gain)*base['pred'] + gain*raw
        score = dict(selected=report(pred,base['truth']),raw=report(raw,base['truth']),audit=audit)
        np.savez_compressed(OUT/f'{tag}.npz',epochs=base['epochs'],truth=base['truth'],pred=pred,raw=raw)
        (OUT/f'{tag}.json').write_text(json.dumps(score,indent=2)+'\n')
        print(tag,selected,score,flush=True)


if __name__ == '__main__': main()
