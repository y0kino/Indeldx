# -*- coding: utf-8 -*-
"""IndelDx v2: axis-routed predictor.
   score = z(POSITION field) + beta * z(EDIT residual from ensemble)
   v1 (prior work) = z(ENS) + 1.0*z(ST)  -> 0.5516
   Test: (a) shrink the edit term, (b) 3-component position field."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def rk1(v): return pd.Series(np.asarray(v,float)).rank(pct=True).fillna(0.5).values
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

print('=== position field variants (no editing term) ===')
cands={
 'ENS_pos only':        {d:zs(ENSP[d]) for d in ids},
 '0.5*ENS_pos+0.5*ST_pos': {d:0.5*zs(ENSP[d])+0.5*zs(STP[d]) for d in ids},
 'third (ENS+ST+PoET)':{d:np.nanmean(np.vstack([zs(ENSP[d]),zs(STP[d]),zs(POETP[d])]),axis=0) for d in ids},
 'ENS + ST_pos':        {d:zs(ENS[d])+zs(STP[d]) for d in ids},
 'ENS + third':         {d:zs(ENS[d])+np.nanmean(np.vstack([zs(ENSP[d]),zs(STP[d]),zs(POETP[d])]),axis=0) for d in ids},
}
for k,v in cands.items(): print('  %-26s %.4f'%(k,off({d:rho(v[d],Y[d]) for d in ids})))

print()
print('=== shrink the EDIT residual (beta sweep) ===')
print('%-6s %10s %10s'%('beta','ENS+STpos','ENS+third'))
best={}
for b in [0,0.1,0.2,0.25,0.3,0.4,0.5,0.6,0.8,1.0]:
    a=off({d:rho(zs(ENS[d])+zs(STP[d])+b*zs(ENS_EDIT[d]),Y[d]) for d in ids})
    c=off({d:rho(zs(ENS[d])+np.nanmean(np.vstack([zs(ENSP[d]),zs(STP[d]),zs(POETP[d])]),axis=0)+b*zs(ENS_EDIT[d]),Y[d]) for d in ids})
    print('%-6.2f %10.4f %10.4f'%(b,a,c))
    best[b]=(a,c)
