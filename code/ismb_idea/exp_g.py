# -*- coding: utf-8 -*-
"""Full fusion search: can we beat prior 0.5516 (ENS+ST w0.5)? and how much of it is real?"""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def run(vd):
    o={}
    for d,v in vd.items():
        r=rho(v,Y[d])
        if r is not None: o[d]=r
    return official(o,S['meta']),o
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}

print('=== weight sweep: ENS + w*ST (official protocol) ===')
best=(None,-9)
for w in [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.5,2.0]:
    v={d:zs(ENS[d])+w*zs(ST[d]) for d in ids}
    o,_=run(v)
    print('  w=%.1f  official=%.4f'%(w,o))
    if o>best[1]: best=(w,o)
print('  BEST w=%.1f official=%.4f'%(best[0],best[1]))
print()
print('=== decompose ST into position-part and edit-part, fuse separately ===')
for wp,we in [(1,0),(1,0.5),(1,1),(0.5,0.5),(1,2),(2,1)]:
    v={}
    for d in ids:
        s=pd.Series(ST[d]); pos=POS[d]
        sp=s.groupby(pos).transform('mean').values
        se=s.values-sp
        v[d]=zs(ENS[d])+wp*zs(sp)+we*zs(se)
    o,_=run(v)
    print('  w_pos=%.1f w_edit=%.1f  official=%.4f'%(wp,we,o))
print()
print('=== does adding the BEST single PLM on top of ENS+ST help? ===')
base={d:0.5*zs(ENS[d])+0.5*zs(ST[d]) for d in ids}
ob,_=run(base); print('  ENS+ST .5 = %.4f'%ob)
for m in ['PoET','Tranception_L_no_retrieval','Progen2_medium','RITA_xl']:
    v={d:0.5*zs(ENS[d])+0.5*zs(ST[d])+0.3*zs(RZ[m][d]) for d in ids}
    o,_=run(v); print('  + 0.3*%-28s = %.4f'%(m,o))
