# -*- coding: utf-8 -*-
"""RIGOR for IndelDx v2: nested LOO selection of (field, beta); permutations; per-family."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; meta=S['meta']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def pospart(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
ENSP={d:pospart(d,ENS[d]) for d in ids}
STP={d:pospart(d,ST[d]) for d in ids}
POETP={d:pospart(d,RZ['PoET'][d]) for d in ids}
ENS_EDIT={d:ENS[d]-ENSP[d] for d in ids}
FIELDS={
 'P2': {d:zs(ENSP[d])+zs(STP[d]) for d in ids},
 'P3': {d:zs(ENSP[d])+zs(STP[d])+zs(POETP[d]) for d in ids},
 'P5': {d:zs(ENSP[d])+zs(STP[d])+zs(RZ['PoET'][d]) for d in ids},
}
BETAS=[0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5]

# --- nested LOO: pick (field,beta) on other assays, apply to held-out ---
scores={}
for d in ids:
    for fn in FIELDS:
        for b in BETAS:
            scores[(d,fn,b)]=rho(zs(FIELDS[fn][d])+b*zs(ENS_EDIT[d]),Y[d])
grid=list(FIELDS)
gr={}
for fn in grid:
    for b in BETAS:
        gr[(fn,b)]=np.array([scores[(d,fn,b)] if scores[(d,fn,b)] is not None else np.nan for d in ids],float)
chosen=[]; loo_v={}
for i,d in enumerate(ids):
    best=None
    for k in gr:
        others=np.delete(gr[k],i)
        m=np.nanmean(others)
        if best is None or m>best[0]: best=(m,k)
    fn,b=best[1]; chosen.append((fn,b))
    loo_v[d]=rho(zs(FIELDS[fn][d])+b*zs(ENS_EDIT[d]),Y[d])
print('=== nested LOO (field and beta chosen without the held-out assay) ===')
from collections import Counter
cc=Counter(chosen)
print('  choices:',dict(cc))
print('  NESTED-LOO official = %.4f'%off(loo_v))
for fn in grid:
    print('  fixed %s b=0.25      = %.4f'%(fn,off({d:scores[(d,fn,0.25)] for d in ids})))
print('  v1 prior (ENS+ST w.5) = %.4f'%off({d:rho(zs(ENS[d])+0.5*zs(ST[d]),Y[d]) for d in ids}))
print('  PoET                  = %.4f'%off({d:rho(RZ['PoET'][d],Y[d]) for d in ids}))

print()
print('=== paired tests of v2 (P5,b=.25) vs references ===')
v2={d:scores[(d,'P5',0.25)] for d in ids}
refs={'PoET':{d:rho(RZ['PoET'][d],Y[d]) for d in ids},
      'ENS':{d:rho(ENS[d],Y[d]) for d in ids},
      'v1 IndelDx':{d:rho(zs(ENS[d])+0.5*zs(ST[d]),Y[d]) for d in ids},
      'ENS+STpos':{d:scores[(d,'P2',0.0)] if False else rho(zs(ENS[d])+zs(STP[d]),Y[d]) for d in ids}}
for nm,rv in refs.items():
    a=[];b=[]
    for d in ids:
        if v2.get(d) is not None and rv.get(d) is not None: a.append(v2[d]);b.append(rv[d])
    a=np.array(a);b=np.array(b)
    print('  vs %-12s %+.4f  p=%.3g  wins %d/%d'%(nm,np.median(a-b),wilcoxon(a-b).pvalue,(a>b).sum(),len(a)))

print()
print('=== NEGATIVE CONTROL: shuffle the edit residual within assay ===')
rng=np.random.default_rng(3)
res=[]
for t in range(20):
    vd={}
    for d in ids:
        sh=rng.permutation(ENS_EDIT[d])
        vd[d]=rho(zs(FIELDS['P5'][d])+0.25*zs(sh),Y[d])
    res.append(off(vd))
print('  real 0.5694 | shuffled edit: mean %.4f sd %.4f max %.4f'%(np.mean(res),np.std(res),np.max(res)))
