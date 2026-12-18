# -*- coding: utf-8 -*-
"""Fast inference: point estimates + paired tests + rank corr (no heavy bootstrap)."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']; meta=S['meta']
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def rk1(v): return pd.Series(np.asarray(v,float)).rank(pct=True).fillna(0.5).values
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def pospart(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
POSF={d:np.nanmean(np.vstack([rk1(RZ['PoET'][d]),rk1(ST[d]),rk1(ENS[d])]),axis=0) for d in ids}
BASE={d:zs(ENS[d])+zs(pospart(d,POSF[d])) for d in ids}

cfgs={
 'PoET (published #1)': {d:rho(RZ['PoET'][d],Y[d]) for d in ids},
 '24-model ensemble':   {d:rho(ENS[d],Y[d]) for d in ids},
 'structure alone':     {d:rho(ST[d],Y[d]) for d in ids},
 'ENS + structure (prior)': {d:rho(zs(ENS[d])+0.5*zs(ST[d]),Y[d]) for d in ids},
 'ENS + struct position':   {d:rho(zs(ENS[d])+zs(pospart(d,ST[d])),Y[d]) for d in ids},
 'ENS + position field':    {d:rho(BASE[d],Y[d]) for d in ids},
}
print('=== FINAL METHOD TABLE (official ProteinGym protocol) ===')
for k,v in cfgs.items(): print('  %-26s %.4f'%(k,off(v)))
print()
print('=== paired vs PoET ===')
res={}
for k,v in cfgs.items():
    if k.startswith('PoET'): continue
    a=[];b=[]
    for d in ids:
        if v.get(d) is not None and cfgs['PoET (published #1)'].get(d) is not None:
            a.append(v[d]);b.append(cfgs['PoET (published #1)'][d])
    a=np.array(a);b=np.array(b);w=wilcoxon(a-b)
    res[k]=dict(delta=float(np.median(a-b)),p=float(w.pvalue),wins=int((a>b).sum()),n=len(a))
    print('  %-26s %+.4f  p=%.3g  wins %d/%d'%(k,np.median(a-b),w.pvalue,(a>b).sum(),len(a)))
print()
# rank correlations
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
    ps=[];es=[]
    for d in ids:
        a,b=ax(d,RZ[m][d])
        if a is not None: ps.append(a)
        if b is not None: es.append(b)
    P[m]=np.median(ps) if ps else np.nan; E[m]=np.median(es) if es else np.nan
o=[off({d:rho(RZ[m][d],Y[d]) for d in ids}) for m in MODS]
pv=[P[m] for m in MODS]; ev=[E[m] for m in MODS]
print('=== axis rank correlations ===')
print('  official vs POSITION axis: %.3f'%spearmanr(o,pv).statistic)
print('  official vs EDIT axis:     %.3f'%spearmanr(o,ev).statistic)
print('  position vs EDIT axis:     %.3f'%spearmanr(pv,ev).statistic)
print('  PoET: position rank %d/%d, edit rank %d/%d'%(
  int(pd.Series(pv).rank(ascending=False)[MODS.index('PoET')]),
  len(MODS),
  int(pd.Series(ev).rank(ascending=False)[MODS.index('PoET')]),len(MODS)))
json.dump(dict(methods={k:float(off(v)) for k,v in cfgs.items()},paired=res,
  rank_corr=dict(pos=float(spearmanr(o,pv).statistic),edit=float(spearmanr(o,ev).statistic),
                 cross=float(spearmanr(pv,ev).statistic)),
  poet=dict(pos_rank=int(pd.Series(pv).rank(ascending=False)[MODS.index('PoET')]),
            edit_rank=int(pd.Series(ev).rank(ascending=False)[MODS.index('PoET')]))),
  open('FINAL_SUMMARY.json','w'),indent=2)
print();print('saved FINAL_SUMMARY.json')
