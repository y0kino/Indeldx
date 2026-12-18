# -*- coding: utf-8 -*-
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']; meta=S['meta']
TDL={d:-DLEN[d] for d in ids}
rng=np.random.default_rng(2026)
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

def ax_rho(d,v):
    ok=np.isfinite(POS[d])&np.isfinite(Y[d])
    if ok.sum()<60: return None,None
    df=pd.DataFrame({'p':POS[d][ok],'v':v[ok],'y':Y[d][ok]})
    g=df.groupby('p')[['v','y']].mean()
    rp=spearmanr(g.v,g.y).statistic if len(g)>10 else None
    dv=df.v-df.groupby('p')['v'].transform('mean'); dy=df.y-df.groupby('p')['y'].transform('mean')
    re_=spearmanr(dv,dy).statistic if dv.std()>1e-12 and dy.std()>1e-12 else None
    return (rp if rp==rp else None),(re_ if re_ is not None and re_==re_ else None)

print('=== BOOTSTRAP: per-model axis rank CI (1000 resamples of assays) ===')
E={m:{} for m in MODS}; P={m:{} for m in MODS}
for m in MODS:
    for d in ids:
        a,b=ax_rho(d,RZ[m][d])
        if a is not None: P[m][d]=a
        if b is not None: E[m][d]=b
rank_edit_samples=[]; rank_pos_samples=[]
for _ in range(1000):
    pick=[ids[i] for i in rng.integers(0,len(ids),len(ids))]
    ev=[];pv=[]
    for m in MODS:
        vv=[E[m][d] for d in pick if d in E[m]]
        pp=[P[m][d] for d in pick if d in P[m]]
        ev.append(np.median(vv) if vv else np.nan); pv.append(np.median(pp) if pp else np.nan)
    ev=np.array(ev);pv=np.array(pv)
    ok=~np.isnan(ev); rank_edit_samples.append(pd.Series(ev[ok]).rank(ascending=False).reindex(range(len(MODS))).values)
    ok2=~np.isnan(pv); rank_pos_samples.append(pd.Series(pv[ok2]).rank(ascending=False).reindex(range(len(MODS))).values)
RE=np.array(rank_edit_samples,float); RP=np.array(rank_pos_samples,float)
out=[]
for i,m in enumerate(MODS):
    ev=[E[m][d] for d in ids if d in E[m]]; pv=[P[m][d] for d in ids if d in P[m]]
    out.append(dict(model=m,
        edit_med=np.median(ev) if ev else np.nan, edit_rank_lo=np.nanpercentile(RE[:,i],2.5), edit_rank_hi=np.nanpercentile(RE[:,i],97.5),
        pos_med=np.median(pv) if pv else np.nan, pos_rank_lo=np.nanpercentile(RP[:,i],2.5), pos_rank_hi=np.nanpercentile(RP[:,i],97.5)))
bt=pd.DataFrame(out)
bt['edit_rank']=bt.edit_med.rank(ascending=False).astype(int)
bt['pos_rank']=bt.pos_med.rank(ascending=False).astype(int)
print(bt.sort_values('pos_rank')[['model','pos_med','pos_rank','pos_rank_lo','pos_rank_hi','edit_med','edit_rank','edit_rank_lo','edit_rank_hi']].head(8).to_string(index=False))
print('...')
print(bt.sort_values('edit_rank')[['model','pos_rank','edit_med','edit_rank','edit_rank_lo','edit_rank_hi']].tail(6).to_string(index=False))
bt.to_csv('final_axis_ci.csv',index=False)

print()
print('=== PER-FAMILY breakdown: is the finding driven by Tsuboyama only? ===')
def fam(d):
    if 'Tsuboyama' in d: return 'Tsuboyama (cDNA display)'
    if 'CAPSD_AAV2S' in d: return 'AAV2 capsid'
    if 'BLAT' in d: return 'BLAT'
    if 'A4_HUMAN' in d: return 'A4 (Alzheimer)'
    if 'HIS7' in d or 'B1LPA6' in d or 'KCNJ2' in d: return 'other large'
    return 'other small'
rows=[]
for d in ids:
    ok=(np.abs(TDL[d])==1)&np.isfinite(POS[d])
    if ok.sum()<60: continue
    pm=pd.Series(Y[d][ok]).groupby(POS[d][ok]).transform('mean')
    sst=((Y[d][ok]-Y[d][ok].mean())**2).sum()
    eta=((pm-Y[d][ok].mean())**2).sum()/sst if sst>0 else np.nan
    rows.append(dict(assay=d,family=fam(d),n=int(ok.sum()),eta2=eta,
        poet=rho(RZ['PoET'][d],Y[d]), ens=rho(ENS[d],Y[d]),
        stpos=rho(zs(ENS[d])+zs(pd.Series(ST[d]).groupby(POS[d]).transform('mean').values),Y[d])))
fd=pd.DataFrame(rows)
print(fd.groupby('family').agg(n_assay=('assay','size'),n_var=('n','sum'),
    eta2=('eta2','median'),poet=('poet','median'),ens=('ens','median'),stpos=('stpos','median')).round(3).to_string())
print()
print('  => eta2 and the method gain are NOT only a Tsuboyama effect if other families agree')
fd.to_csv('final_families.csv',index=False)
