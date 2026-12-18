# -*- coding: utf-8 -*-
"""Light bootstrap (300x) for rank CIs - officially needed in the paper."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
TDL={d:-DLEN[d] for d in ids}
rng=np.random.default_rng(4242)
def ax(d,v):
    ok=np.isfinite(POS[d])&np.isfinite(Y[d])
    if ok.sum()<60: return None,None
    df=pd.DataFrame({'p':POS[d][ok],'v':v[ok],'y':Y[d][ok]})
    g=df.groupby('p')[['v','y']].mean()
    rp=spearmanr(g.v,g.y).statistic if len(g)>10 else None
    dv=df.v-df.groupby('p')['v'].transform('mean'); dy=df.y-df.groupby('p')['y'].transform('mean')
    re_=spearmanr(dv,dy).statistic if dv.std()>1e-12 and dy.std()>1e-12 else None
    return (rp if rp==rp else None),(re_ if re_ is not None and re_==re_ else None)
P={};E={}
for m in MODS:
    for d in ids:
        a,b=ax(d,RZ[m][d])
        if a is not None: P.setdefault(m,{})[d]=a
        if b is not None: E.setdefault(m,{})[d]=b
RS={'edit':[], 'pos':[]}
for _ in range(300):
    pick=[ids[i] for i in rng.integers(0,len(ids),len(ids))]
    pv=np.array([np.median([P[m][d] for d in pick if d in P[m]]) if any(d in P[m] for d in pick) else np.nan for m in MODS])
    ev=np.array([np.median([E[m][d] for d in pick if d in E[m]]) if any(d in E[m] for d in pick) else np.nan for m in MODS])
    RS['pos'].append(pd.Series(pv).rank(ascending=False).reindex(range(len(MODS))).values)
    RS['edit'].append(pd.Series(ev).rank(ascending=False).reindex(range(len(MODS))).values)
RP=np.array(RS['pos'],float); RE=np.array(RS['edit'],float)
rows=[]
for i,m in enumerate(MODS):
    pv=np.median(list(P[m].values())); ev=np.median(list(E[m].values()))
    rows.append(dict(model=m,pos=pv,pos_rank=float(pd.Series([np.median(list(P[x].values())) for x in MODS]).rank(ascending=False)[i]),
      pos_lo=float(np.nanpercentile(RP[:,i],2.5)),pos_hi=float(np.nanpercentile(RP[:,i],97.5)),
      edit=ev,edit_rank=float(pd.Series([np.median(list(E[x].values())) for x in MODS]).rank(ascending=False)[i]),
      edit_lo=float(np.nanpercentile(RE[:,i],2.5)),edit_hi=float(np.nanpercentile(RE[:,i],97.5))))
t=pd.DataFrame(rows).sort_values('pos_rank')
print(t[['model','pos','pos_rank','pos_lo','pos_hi','edit','edit_rank','edit_lo','edit_hi']].head(10).to_string(index=False))
print('...')
print(t[['model','pos','pos_rank','pos_lo','pos_hi','edit','edit_rank','edit_lo','edit_hi']].tail(6).to_string(index=False))
t.to_csv('final_axis_ci_light.csv',index=False)
print()
print('PoET edit rank CI: [%.0f, %.0f] (point %.0f)'%(
  t[t.model=='PoET'].edit_lo.iloc[0],t[t.model=='PoET'].edit_hi.iloc[0],t[t.model=='PoET'].edit_rank.iloc[0]))
