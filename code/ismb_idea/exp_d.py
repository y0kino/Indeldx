# -*- coding: utf-8 -*-
"""DECISIVE: if the benchmark's per-assay Spearman is dominated by the position axis,
   then model RANKINGS on the official metric do not reflect edit-level ability.
   Test: rank all 24 models on (a) official, (b) position axis, (c) edit axis."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd
from scipy.stats import spearmanr
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']

def axes(v_by_assay):
    """given per-assay predictor vector, return (pos_axis, edit_axis) per-assay rho"""
    P={};E={}
    for d in ids:
        v=v_by_assay[d]; y=Y[d]; pos=POS[d]
        ok=np.isfinite(v)&np.isfinite(y)&np.isfinite(pos)
        if ok.sum()<60: continue
        # position axis: aggregate to per-position means
        df=pd.DataFrame({'pos':pos[ok],'v':v[ok],'y':y[ok]})
        g=df.groupby('pos')[['v','y']].mean()
        if len(g)<12: continue
        rp=spearmanr(g.v,g.y).statistic
        # edit axis: within-position deviations
        vm=df.groupby('pos')['v'].transform('mean').values
        ym=df.groupby('pos')['y'].transform('mean').values
        dv=df.v.values-vm; dy=df.y.values-ym
        re=spearmanr(dv,dy).statistic if np.std(dv)>1e-12 and np.std(dy)>1e-12 else None
        if rp==rp: P[d]=rp
        if re is not None and re==re: E[d]=re
    return P,E

rows=[]
for m in MODS:
    vec={d:RZ[m][d] for d in ids}
    P,E=axes(vec)
    off=official({d:rho(vec[d],Y[d]) for d in ids if rho(vec[d],Y[d]) is not None},S['meta'])
    rows.append(dict(model=m, official=off, pos_axis=np.median(list(P.values())) if P else np.nan,
                     edit_axis=np.median(list(E.values())) if E else np.nan,
                     n_pos=len(P), n_edit=len(E)))
df=pd.DataFrame(rows).sort_values('official',ascending=False)
df['rank_off']=df.official.rank(ascending=False).astype(int)
df['rank_pos']=df.pos_axis.rank(ascending=False).astype(int)
df['rank_edit']=df.edit_axis.rank(ascending=False).astype(int)
print('=== model rankings on three axes ===')
print(df[['model','official','pos_axis','edit_axis','rank_off','rank_pos','rank_edit']].to_string(index=False))
print()
print('Rank correlation official vs pos_axis : %.3f'%spearmanr(df.official,df.pos_axis).statistic)
print('Rank correlation official vs edit_axis: %.3f'%spearmanr(df.official,df.edit_axis).statistic)
print('Rank correlation pos_axis vs edit_axis: %.3f'%spearmanr(df.pos_axis,df.edit_axis).statistic)
df.to_csv('three_axes.csv',index=False)
