# -*- coding: utf-8 -*-
"""CRITICAL CONTROLS. Prior work died here: 'structure is just another weak predictor'.
   Must show: (1) structure gain persists as ensemble grows
              (2) random/tangent features do NOT gain
              (3) structure gain is NOT explained by length/position""" 
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
rng=np.random.default_rng(0)
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def run_weights(wf):
    vd={}
    for d in ids:
        s=rho(wf(d),Y[d])
        if s is not None: vd[d]=s
    return official(vd,S['meta']), vd

print('=== CONTROL 1: does structure gain survive as ensemble grows? ===')
# order models by quality
qual={m:np.median([rho(RZ[m][d],Y[d]) for d in ids if rho(RZ[m][d],Y[d]) is not None]) for m in MODS}
order=sorted(MODS,key=lambda m:-qual[m])
print('%-4s %8s %8s %8s'%('n','ENS','ENS+ST','gain'))
for n in [1,2,4,8,16,24]:
    grp=order[:n]
    vd_a={};vd_b={}
    for d in ids:
        e=np.nanmean(np.vstack([RZ[m][d] for m in grp]),axis=0)
        a=rho(e,Y[d]); 
        if a is not None: vd_a[d]=a
        b=rho(0.5*zs(e)+0.5*zs(ST[d]),Y[d])
        if b is not None: vd_b[d]=b
    oa=official(vd_a,S['meta']); ob=official(vd_b,S['meta'])
    print('%-4d %8.4f %8.4f %+8.4f'%(n,oa,ob,ob-oa))

print()
print('=== CONTROL 2: random-feature negative control ===')
for label,gen in [('random uniform',lambda d:rng.random(len(Y[d]))),
                  ('random gaussian',lambda d:rng.normal(size=len(Y[d]))),
                  ('shuffled STRUCT',lambda d:rng.permutation(ST[d]))]:
    vd={};base={}
    for d in ids:
        e=np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0)
        a=rho(e,Y[d])
        if a is not None: base[d]=a
        b=rho(0.5*zs(e)+0.5*zs(gen(d)),Y[d])
        if b is not None: vd[d]=b
    ob=official(vd,S['meta']); oa=official(base,S['meta'])
    print('  %-18s ENS=%.4f  +ctrl=%.4f  delta=%+.4f'%(label,oa,ob,ob-oa))

print()
print('=== CONTROL 3: is structure gain explained by position/length? ===')
# build residual structure = ST with per-position mean removed, see if gain vanishes
vd1={};vd2={}
for d in ids:
    e=np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0)
    pos=POS[d]; 
    s=pd.Series(ST[d])
    s_pos=s.groupby(pos).transform('mean').values
    s_res=s.values-s_pos
    a=rho(0.5*zs(e)+0.5*zs(ST[d]),Y[d])
    if a is not None: vd1[d]=a
    b=rho(0.5*zs(e)+0.5*zs(s_res),Y[d])
    if b is not None: vd2[d]=b
print('  with full STRUCT   official=%.4f'%official(vd1,S['meta']))
print('  with position-removed STRUCT (pure edit signal) official=%.4f'%official(vd2,S['meta']))
