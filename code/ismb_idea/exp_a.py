# -*- coding: utf-8 -*-
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)

# ensemble = mean of all 24 model ranks
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in S['MODS']]),axis=0) for d in ids}

def run(fn):
    vd={}
    for d in ids:
        v=fn(d)
        s=rho(v,Y[d])
        if s is not None: vd[d]=s
    return official(vd,S['meta']), vd

cands={}
cands['A: ENS']         = lambda d: ENS[d]
cands['B: STRUCT']      = lambda d: ST[d]
cands['C: add 50/50']   = lambda d: 0.5*zs(ENS[d])+0.5*zs(ST[d])
cands['D: mult']        = lambda d: zs(ENS[d])*zs(ST[d])
cands['E: add 0.6/0.4'] = lambda d: 0.6*zs(ENS[d])+0.4*zs(ST[d])
cands['F: rank-sum']    = lambda d: pd.Series(ENS[d]).rank(pct=True).values+pd.Series(ST[d]).rank(pct=True).values

print('%-20s %s'%('配置','官方口径'))
res={}
for k,fn in cands.items():
    v,vd=run(fn); res[k]=(v,vd)
    print('%-20s %.4f'%(k,v))
print()
# paired vs ENS
print('--- paired vs ENS (per-assay Spearman) ---')
for k in ['C: add 50/50','D: mult','E: add 0.6/0.4','F: rank-sum']:
    a=[];b=[]
    for d in ids:
        if d in res[k][1] and d in res['A: ENS'][1]:
            a.append(res[k][1][d]); b.append(res['A: ENS'][1][d])
    a=np.array(a);b=np.array(b); diff=a-b
    w=wilcoxon(diff)
    print('%-16s diff=%+.4f p=%.3g wins %d/%d'%(k,diff.mean(),w.pvalue,(diff>0).sum(),len(diff)))
