# -*- coding: utf-8 -*-
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
TDL={d:-DLEN[d] for d in ids}
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def rk1(v): return pd.Series(np.asarray(v,float)).rank(pct=True).fillna(0.5).values
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def off(vd):
    clean={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(clean,S['meta'])
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def pospart(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
POSF={d:np.nanmean(np.vstack([rk1(RZ['PoET'][d]),rk1(ST[d]),rk1(ENS[d])]),axis=0) for d in ids}
BASE={d:zs(ENS[d])+zs(pospart(d,POSF[d])) for d in ids}

print('=== TABLE 2 (fixed): label efficiency ===')
def run_k(k):
    vd={}; fracs=[]
    for d in ids:
        pos=POS[d]; y=Y[d]; ok=np.isfinite(pos)
        up=np.unique(pos[ok])
        if len(up)<k+10: continue
        anch=up[np.unique(np.round(np.linspace(0,len(up)-1,k)).astype(int))]
        av={a:np.nanmean(y[ok][pos[ok]==a]) for a in anch}
        f=np.interp(pos[ok],sorted(av),[av[a] for a in sorted(av)])
        hold=~np.isin(pos[ok],anch)
        if hold.sum()<60: continue
        fracs.append(len(anch)/len(up))
        s=rho(zs(BASE[d][ok][hold])+zs(f[hold]),y[ok][hold])
        if s is not None: vd[d]=s
    return (off(vd) if vd else None), vd, (np.median(fracs) if fracs else None)
b0={d:rho(BASE[d],Y[d]) for d in ids}
print('  k=0   zero-shot baseline                     %.4f'%off(b0))
prev=off(b0)
for k in [5,10,20,30]:
    o,vd,fr=run_k(k)
    print('  k=%-3d labels = %4.1f%% of positions        %.4f  (%+.4f vs k=0)'%(k,100*fr,o,o-prev))

print()
print('=== TABLE 3 (fixed): per-model axis ranks, official vs position vs edit ===')
def ax_rho(d,v):
    ok=np.isfinite(POS[d])&np.isfinite(Y[d])
    if ok.sum()<60: return None,None
    df=pd.DataFrame({'p':POS[d][ok],'v':v[ok],'y':Y[d][ok]})
    g=df.groupby('p')[['v','y']].mean()
    rp=spearmanr(g.v,g.y).statistic if len(g)>10 else None
    dv=df.v-df.groupby('p')['v'].transform('mean'); dy=df.y-df.groupby('p')['y'].transform('mean')
    re_=spearmanr(dv,dy).statistic if dv.std()>1e-12 and dy.std()>1e-12 else None
    return rp,re_
rows=[]
for m in MODS:
    ps=[];es=[]
    for d in ids:
        a,b=ax_rho(d,RZ[m][d])
        if a is not None and a==a: ps.append(a)
        if b is not None and b==b: es.append(b)
    rows.append(dict(model=m,official=off({d:rho(RZ[m][d],Y[d]) for d in ids}),
        pos=np.median(ps) if ps else np.nan, edit=np.median(es) if es else np.nan,
        n_pos=len(ps),n_edit=len(es)))
t3=pd.DataFrame(rows)
t3['r_off']=t3.official.rank(ascending=False).astype(int)
t3['r_pos']=t3.pos.rank(ascending=False).astype(int)
t3['r_edit']=t3.edit.rank(ascending=False).astype(int)
print(t3.sort_values('r_off')[['model','official','pos','edit','r_off','r_pos','r_edit']].to_string(index=False))
print()
print('  rank corr(official, position axis) = %.3f'%spearmanr(t3.official,t3.pos).statistic)
print('  rank corr(official, edit axis)     = %.3f'%spearmanr(t3.official,t3.edit).statistic)
print('  rank corr(position, edit axis)     = %.3f'%spearmanr(t3.pos,t3.edit).statistic)
t3.to_csv('final_table3_axes.csv',index=False)
