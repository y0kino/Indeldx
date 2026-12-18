# -*- coding: utf-8 -*-
"""Can a TWO-AXIS construction beat the official #1 and the prior ensemble+structure?"""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def run(vd_pairs):
    vd={}
    for d,v in vd_pairs.items():
        s=rho(v,Y[d])
        if s is not None: vd[d]=s
    return official(vd,S['meta']),vd

ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def decomp(d,vec):
    pos=POS[d]; s=pd.Series(vec)
    b=s.groupby(pos).transform('mean').values
    return b, vec-b   # position part, edit part

res={}
res['PoET']      = {d:RZ['PoET'][d] for d in ids}
res['ENS']       = ENS
res['ENS+ST .5'] = {d:0.5*zs(ENS[d])+0.5*zs(ST[d]) for d in ids}
# two-axis: position from PoET, edit from edit-specialist
EDIT_PROXY='Tranception_L_no_retrieval'   # globally rank-1 on edit axis
for wname,w in [('T1',1.0),('T0.5',0.5),('T2',2.0)]:
    v={}
    for d in ids:
        pb,pe=decomp(d,RZ['PoET'][d])
        eb,ee=decomp(d,RZ[EDIT_PROXY][d])
        v[d]=zs(pb)+w*zs(ee)
    res['2axis PoET+TrL w=%s'%wname]=v
for wname,w in [('T1',1.0),('T0.5',0.5)]:
    v={}
    for d in ids:
        pb,pe=decomp(d,ENS[d])
        eb,ee=decomp(d,RZ[EDIT_PROXY][d])
        v[d]=zs(pb)+w*zs(ee)
    res['2axis ENS+TrL w=%s'%wname]=v
print('%-26s %-8s'%('config','official'))
out={}
for k,v in res.items():
    o,vd=run(v); out[k]=(o,vd)
    print('%-26s %.4f'%(k,o))
print()
print('--- paired vs PoET ---')
for k in res:
    if k=='PoET': continue
    a=[];b=[]
    for d in ids:
        if d in out[k][1] and d in out['PoET'][1]:
            a.append(out[k][1][d]);b.append(out['PoET'][1][d])
    a=np.array(a);b=np.array(b);w=wilcoxon(a-b)
    print('%-26s diff=%+.4f p=%.3g wins %d/%d'%(k,np.median(a-b),w.pvalue,(a>b).sum(),len(a)))
