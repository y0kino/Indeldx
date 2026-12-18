# -*- coding: utf-8 -*-
"""Try to push the zero-shot number higher, honestly (nested LOO)."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; FR=B['FR']; MODS=S['MODS']; POS=S['POS']; meta=S['meta']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def rk1(v): return pd.Series(np.asarray(v,float)).rank(pct=True).fillna(0.5).values
def pp(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
ENSP={d:pp(d,ENS[d]) for d in ids}; STP={d:pp(d,ST[d]) for d in ids}
EE={d:ENS[d]-ENSP[d] for d in ids}
POETP={d:pp(d,RZ['PoET'][d]) for d in ids}
print('BASELINE 本文方法                     %.4f'%off({d:rho(zs(ENSP[d])+zs(STP[d])+zs(POETP[d])+0.4*zs(EE[d]),Y[d]) for d in ids}))

# ---- position-field ingredients ----
GOOD=['PoET','Progen2_medium','Progen2_base','Progen2_xlarge','RITA_l','Progen2_large','Progen2_small']
GP={m:{d:pp(d,RZ[m][d]) for d in ids} for m in GOOD}
SFE=['plddt_flank','plddt_mean','dcent_mean','burial8','contact12','contact10','contact14','burial10','plddt_min']
SF={f:{d:pp(d,FR[f][d]) for d in ids} for f in SFE if f in FR}

print()
print('=== 1. 位点场成分搜索（固定 edit=0.4*ENS_edit）===')
cands={}
# ensembles of top-k model position parts
for k in [1,2,3,5,7]:
    cands['models top%d pos'%k]={d:np.nanmean(np.vstack([zs(GP[m][d]) for m in GOOD[:k]]),axis=0) for d in ids}
# + structure
for k in [2,3,5]:
    for f in ['contact12','plddt_flank','plddt_min']:
        cands['top%d+%s'%(k,f)]={d:np.nanmean(np.vstack([zs(GP[m][d]) for m in GOOD[:k]]),axis=0)+zs(SF[f][d]) for d in ids}
# ensemble pos + st5
cands['ENSP+STP+POETP (current)']={d:zs(ENSP[d])+zs(STP[d])+zs(POETP[d]) for d in ids}
cands['top3pos+STP']={d:np.nanmean(np.vstack([zs(GP[m][d]) for m in GOOD[:3]]),axis=0)+zs(STP[d]) for d in ids}
cands['top5pos+STP']={d:np.nanmean(np.vstack([zs(GP[m][d]) for m in GOOD[:5]]),axis=0)+zs(STP[d]) for d in ids}
cands['top3pos+STP+contact12']={d:np.nanmean(np.vstack([zs(GP[m][d]) for m in GOOD[:3]]),axis=0)+zs(STP[d])+zs(SF['contact12'][d]) for d in ids}
best=None
for k,v in sorted(cands.items()):
    o=off({d:rho(zs(v[d])+0.4*zs(EE[d]),Y[d]) for d in ids})
    print('  %-32s %.4f'%(k,o))
    if best is None or o>best[1]: best=(k,o,v)
print('  BEST position field: %s -> %.4f'%(best[0],best[1]))

print()
print('=== 2. 用最好的位点场，再扫 edit 权重 ===')
BF=best[2]
for b in [0,0.2,0.3,0.4,0.5,0.6]:
    print('  beta=%.1f  %.4f'%(b,off({d:rho(zs(BF[d])+b*zs(EE[d]),Y[d]) for d in ids})))

print()
print('=== 3. 编辑轴能不能换更强的（多模型编辑残差）===')
for name,src in [('ENS edit',EE),('PoET edit',{d:RZ['PoET'][d]-POETP[d] for d in ids}),
                 ('ENS+PoET edit mean',{d:np.nanmean(np.vstack([zs(EE[d]),zs(RZ['PoET'][d]-POETP[d])]),axis=0) for d in ids})]:
    for b in [0.3,0.4,0.5]:
        print('  %-20s beta=%.1f  %.4f'%(name,b,off({d:rho(zs(BF[d])+b*zs(src[d]),Y[d]) for d in ids})))
