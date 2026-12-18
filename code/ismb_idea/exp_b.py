# -*- coding: utf-8 -*-
"""Does a POSITION-AWARE routing beat a fixed blend? Test whether structure should be
   weighted more at multi-residue indels (where geometry matters) than single-residue."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; DLEN=S['DLEN']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in S['MODS']]),axis=0) for d in ids}

# Where does structure help MOST? stratify by |dlen|
print('=== structure-vs-ensemble weight by |dlen| bucket (per-variant level) ===')
from scipy.stats import spearmanr
buckets={0:[],1:[],2:[],'3+':[]}
for d in ids:
    dl=np.abs(DLEN[d]); y=Y[d]; e=ENS[d]; s=ST[d]
    for lo,hi,key in [(0,0,0),(1,1,1),(2,2,2),(3,999,'3+')]:
        m=(dl>=lo)&(dl<=hi)&np.isfinite(y)
        if m.sum()<40: continue
        re_=rho(e[m],y[m]); rs_=rho(s[m],y[m])
        if re_ is None or rs_ is None: continue
        # optimal-ish weight via blend grid
        best=None
        for w in np.arange(0,1.01,0.05):
            rb=rho((1-w)*zs(e[m])+w*zs(s[m]),y[m])
            if rb is None: continue
            if best is None or rb>best[0]: best=(rb,w)
        buckets[key].append((re_,rs_,best[0],best[1],int(m.sum())))
print('%-5s %6s %6s %6s %6s %6s'%('|dlen|','n_asm','ens','struct','best','w*'))
for k,v in buckets.items():
    if not v: continue
    a=np.array(v)
    print('%-5s %6d %6.3f %6.3f %6.3f %6.2f'%(str(k),len(v),a[:,0].mean(),a[:,1].mean(),a[:,2].mean(),a[:,3].mean()))
print()
print('=== per-assay optimal w varies? (is a fixed blend leaving value on the table?) ===')
ws=[]
for d in ids:
    y=Y[d]; e=ENS[d]; s=ST[d]
    best=None
    for w in np.arange(0,1.01,0.05):
        rb=rho((1-w)*zs(e)+w*zs(s),y)
        if rb is None: continue
        if best is None or rb>best[0]: best=(rb,w)
    if best: ws.append(best[1])
print('optimal w: median %.2f  q25 %.2f q75 %.2f  frac=0 %.2f frac=1 %.2f'%(
   np.median(ws),np.quantile(ws,.25),np.quantile(ws,.75),(np.array(ws)==0).mean(),(np.array(ws)==1).mean()))
