# -*- coding: utf-8 -*-
"""RIGOR: is the position-only structure (ST_pos) gain real, or a leaky artifact?
   Weight chosen on same data = selection bias. Do leave-one-assay-out weight selection."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import wilcoxon, spearmanr
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
STP={}; STE={}
for d in ids:
    s=pd.Series(ST[d]); pos=POS[d]
    b=s.groupby(pos).transform('mean').values
    STP[d]=b; STE[d]=ST[d]-b

def sc(d,v): return rho(v,Y[d])
def off(vd): return official({k:v for k,v in vd.items() if v is not None},S['meta'])

print('=== A. is ST_pos just a position-prior (would any position-indexed vector do)? ===')
# control: use POSITION INDEX itself as an oracle-free "structural" signal
vd_pos={d:sc(d,POS[d]) for d in ids}
print('  position index alone          official=%.4f'%off(vd_pos))
# control: position mean of ENS (=the model's own position effect)
vd_ensp={}; vd_stp={}
for d in ids:
    s=pd.Series(ENS[d]); pos=POS[d]
    vd_ensp[d]=sc(d,s.groupby(pos).transform('mean').values)
    vd_stp[d]=sc(d,STP[d])
print('  ENS position-part alone       official=%.4f'%off(vd_ensp))
print('  ST  position-part alone       official=%.4f'%off(vd_stp))

print()
print('=== B. LOO weight selection (honest, no per-assay tuning) ===')
grid=np.arange(0,1.51,0.1)
# for each held-out assay, pick w maximizing mean official-ish gain over the OTHER assays
def gain_for(w, d):
    return sc(d, zs(ENS[d])+w*zs(STP[d]))
G=np.array([[gain_for(w,d) for w in grid] for d in ids])   # assays x weights
G=np.where(np.isnan(G),np.nan,G)
loo_pred=[]; direct={}
for i,d in enumerate(ids):
    others=np.delete(G,i,axis=0)
    mean_over_others=np.nanmean(others,axis=0)
    wbest=grid[int(np.nanargmax(mean_over_others))]
    loo_pred.append((d,wbest))
ws=[w for _,w in loo_pred]
print('  LOO-selected w: median %.1f  q25 %.1f q75 %.1f'%(np.median(ws),np.quantile(ws,.25),np.quantile(ws,.75)))
vd_loo={d:sc(d,zs(ENS[d])+w*zs(STP[d])) for d,w in loo_pred}
print('  LOO protocol official=%.4f'%off(vd_loo))
for w in [0.0,0.5,1.0]:
    vd={d:sc(d,zs(ENS[d])+w*zs(STP[d])) for d in ids}
    print('  fixed w=%.1f           official=%.4f'%(w,off(vd)))

print()
print('=== C. paired significance of the winner vs PoET and vs prior 0.5516 recipe ===')
def paired(vdict,ref):
    a=[];b=[]
    for d in ids:
        if vdict.get(d) is not None and ref.get(d) is not None:
            a.append(vdict[d]);b.append(ref[d])
    a=np.array(a);b=np.array(b)
    return np.median(a-b), wilcoxon(a-b).pvalue, (a>b).sum(), len(a)
v_poet={d:sc(d,RZ['PoET'][d]) for d in ids}
v_ens={d:sc(d,ENS[d]) for d in ids}
v_prior={d:sc(d,zs(ENS[d])+0.5*zs(ST[d])) for d in ids}
v_win ={d:sc(d,zs(ENS[d])+1.0*zs(STP[d])) for d in ids}
v_win2={d:sc(d,zs(ENS[d])+1.0*zs(STP[d])+0.3*zs(RZ['PoET'][d])) for d in ids}
for nm,v in [('ST_pos+ENS',v_win),('ST_pos+ENS+0.3PoET',v_win2)]:
    for rn,ref in [('PoET',v_poet),('prior 0.5516',v_prior)]:
        m,p,w,n=paired(v,ref)
        print('  %-20s vs %-13s: %+.4f p=%.3g wins %d/%d'%(nm,rn,m,p,w,n))
