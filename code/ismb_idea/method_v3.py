# -*- coding: utf-8 -*-
"""TRUE axis routing: score = z(POSITION field) + beta*z(EDIT field), no overlap."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']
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
# richer position field: also use structure's full value (not just pos part) and PoET full
POSFIELD={
 'P1 ENSpos':           {d:zs(ENSP[d]) for d in ids},
 'P2 ENSpos+STpos':     {d:zs(ENSP[d])+zs(STP[d]) for d in ids},
 'P3 ENSpos+STpos+PoETpos': {d:zs(ENSP[d])+zs(STP[d])+zs(POETP[d]) for d in ids},
 'P4 ENSpos+ST(full)':  {d:zs(ENSP[d])+zs(ST[d]) for d in ids},
 'P5 ENSpos+STpos+PoET(full)': {d:zs(ENSP[d])+zs(STP[d])+zs(RZ['PoET'][d]) for d in ids},
}
print('=== routing grid: z(P) + beta*z(ENS_EDIT) ===')
print('%-30s'%'position field'+''.join('%8s'%('b=%.2f'%b) for b in [0,0.25,0.5,0.75,1.0,1.5,2.0]))
results={}
for pn,pv in POSFIELD.items():
    row=[]
    for b in [0,0.25,0.5,0.75,1.0,1.5,2.0]:
        o=off({d:rho(zs(pv[d])+b*zs(ENS_EDIT[d]),Y[d]) for d in ids})
        row.append(o); results[(pn,b)]=o
    best_b=max([0,0.25,0.5,0.75,1.0,1.5,2.0],key=lambda b:results[(pn,b)])
    print('%-30s'%pn+''.join('%8.4f'%v for v in row)+'   best b=%.2f -> %.4f'%(best_b,results[(pn,best_b)]))
print()
print('reference: PoET 0.5169 | ENS 0.5230 | prior IndelDx (ENS+ST w.5) 0.5492 | ENS+STpos 0.5560')
