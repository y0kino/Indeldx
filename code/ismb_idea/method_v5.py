# -*- coding: utf-8 -*-
"""Why does beta=0.25 win? Mechanism: edit residual is noisy per-variant but
   position-aligned. Test: (a) optimal beta by assay size, (b) per-family."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
TDL={d:-DLEN[d] for d in ids}
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def pospart(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
ENSP={d:pospart(d,ENS[d]) for d in ids}
STP={d:pospart(d,ST[d]) for d in ids}
POETP={d:pospart(d,RZ['PoET'][d]) for d in ids}
ENS_EDIT={d:ENS[d]-ENSP[d] for d in ids}
P={d:zs(ENSP[d])+zs(STP[d])+zs(RZ['PoET'][d]) for d in ids}

print('=== per-asay optimal beta (does it really want shrinkage everywhere?) ===')
rows=[]
for d in ids:
    best=None
    for b in [0,0.1,0.25,0.5,1.0]:
        s=rho(zs(P[d])+b*zs(ENS_EDIT[d]),Y[d])
        if s is None: continue
        if best is None or s>best[0]: best=(s,b)
    if best: rows.append(dict(assay=d,n=len(Y[d]),beta=best[1],single=(np.abs(TDL[d])==1).sum(),
                             wizn=(np.abs(TDL[d])>1).sum()))
t=pd.DataFrame(rows)
print('  beta distribution:', t.beta.value_counts().sort_index().to_dict())
print('  median optimal beta = %.2f'%t.beta.median())
print('  frac where beta=0 (edit term hurts): %.2f'%(t.beta==0).mean())
print()
print('=== by assay size ===')
t['size_bin']=pd.cut(t.n,[0,150,300,1000,300000],labels=['<150','150-300','300-1k','>1k'])
print(t.groupby('size_bin',observed=True).agg(n_asm=('assay','size'),med_beta=('beta','median')).to_string())
print()
print('=== by indel type ===')
t['kind']=np.where(t.wizn>t.single,'multiresidue','single-residue')
print(t.groupby('kind').agg(n_asm=('assay','size'),med_beta=('beta','median')).to_string())
print()
print('=== fixed beta grid, full official protocol ===')
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])
for b in [0,0.1,0.2,0.25,0.3,0.4,0.5,0.7,1.0]:
    print('  beta=%.2f  %.4f'%(b,off({d:rho(zs(P[d])+b*zs(ENS_EDIT[d]),Y[d]) for d in ids})))
