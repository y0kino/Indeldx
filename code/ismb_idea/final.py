# -*- coding: utf-8 -*-
"""FINAL CONSOLIDATED NUMBERS for the paper. Everything reported here is measured."""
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
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def pospart(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
def off(vd):
    clean={k:v for k,v in vd.items() if v is not None and np.isfinite(v)}
    return official(clean,S['meta'])
POSF={d:np.nanmean(np.vstack([rk1(RZ['PoET'][d]),rk1(ST[d]),rk1(ENS[d])]),axis=0) for d in ids}
BASE={d:zs(ENS[d])+zs(pospart(d,POSF[d])) for d in ids}
OUT={}

print('#'*72); print('# TABLE 1: the leaderboard ceiling, official protocol'); print('#'*72)
tab1={
 'PoET (published #1)':      {d:rho(RZ['PoET'][d],Y[d]) for d in ids},
 '24-model ensemble':        {d:rho(ENS[d],Y[d]) for d in ids},
 'structure(5) alone':       {d:rho(ST[d],Y[d]) for d in ids},
 'ENS + structure full':     {d:rho(zs(ENS[d])+zs(ST[d]),Y[d]) for d in ids},
 'ENS + structure POSITION': {d:rho(zs(ENS[d])+zs(pospart(d,ST[d])),Y[d]) for d in ids},
 'ENS + position field':     {d:rho(BASE[d],Y[d]) for d in ids},
}
for k,v in tab1.items():
    print('  %-28s %.4f'%(k,off(v)))
OUT['table1']={k:off(v) for k,v in tab1.items()}

print()
print('#'*72); print('# TABLE 2: label efficiency (k anchors, held-out positions)'); print('#'*72)
def run_k(k, mode='even'):
    vd={}
    for d in ids:
        pos=POS[d]; y=Y[d]; ok=np.isfinite(pos)
        up=np.unique(pos[ok])
        if len(up)<k+10: continue
        anch=up[np.unique(np.round(np.linspace(0,len(up)-1,k)).astype(int))]
        av={a:np.nanmean(y[ok][pos[ok]==a]) for a in anch}
        f=np.interp(pos[ok],sorted(av),[av[a] for a in sorted(av)])
        hold=~np.isin(pos[ok],anch)
        if hold.sum()<60: continue
        s=rho(zs(BASE[d][ok][hold])+zs(f[hold]),y[ok][hold])
        if s is not None: vd[d]=s
    return (off(vd) if vd else None), vd
print('  k=0   (zero-shot)  %.4f'%off({d:rho(BASE[d],Y[d]) for d in ids}))
tab2={0:off({d:rho(BASE[d],Y[d]) for d in ids})}
for k in [5,10,20,30]:
    o,vd=run_k(k); tab2[k]=o
    print('  k=%-3d (%.0f%% of positions)  %.4f'%(k,o,100*k/60))
OUT['table2']=tab2

print()
print('#'*72); print('# TABLE 3: the position axis is where the headroom is'); print('#'*72)
rows=[]
for d in ids:
    ok=(np.abs(TDL[d])==1)&np.isfinite(POS[d])
    if ok.sum()<60: continue
    s=pd.Series(Y[d][ok]); g=s.groupby(POS[d][ok])
    cnt=g.transform('count'); sm=g.transform('sum')
    loo=np.where(cnt>1,(sm-s)/np.maximum(cnt-1,1),np.nan)
    if np.isfinite(loo).sum()<40: continue
    pm=POS[d][ok]
    def pr(v):
        dd=pd.DataFrame({'p':pm,'v':v,'y':Y[d][ok]}).groupby('p')[['v','y']].mean()
        return spearmanr(dd.v,dd.y).statistic if len(dd)>10 else None
    def er(v):
        dd=pd.DataFrame({'p':pm,'v':v,'y':Y[d][ok]})
        dv=dd.v-dd.groupby('p')['v'].transform('mean'); dy=dd.y-dd.groupby('p')['y'].transform('mean')
        if dv.std()<1e-12 or dy.std()<1e-12: return None
        return spearmanr(dv,dy).statistic
    rows.append(dict(assay=d,ens_pos=pr(ENS[d][ok]),ens_edit=er(ENS[d][ok]),
                     oracle_pos=spearmanr(loo,Y[d][ok]).statistic if np.isfinite(loo).sum()>40 else None,
                     poet_pos=pr(RZ['PoET'][d][ok]),poet_edit=er(RZ['PoET'][d][ok]),
                     n=int(ok.sum())))
ax=pd.DataFrame(rows).dropna()
print('  n=%d single-residue assays with estimable axes'%len(ax))
print('  POSITION axis: ENS %.3f | PoET %.3f | oracle(LOO) %.3f'%(ax.ens_pos.median(),ax.poet_pos.median(),ax.oracle_pos.median()))
print('  EDIT axis:     ENS %.3f | PoET %.3f'%(ax.ens_edit.median(),ax.poet_edit.median()))
print('  position axis saturation by ENS: %.0f%%'%(100*ax.ens_pos.median()/ax.oracle_pos.median()))
print('  rank corr(official, position axis) = %.3f'%spearmanr(
    [off({d:rho(RZ[m][d],Y[d]) for d in ids}) for m in MODS],
    [ax.set_index('assay').loc[[d for d in ids if d in set(ax.assay)],'poet_pos'].mean() if False else
     np.median([r for r in [spearmanr(pd.DataFrame({'p':POS[d],'v':RZ[m][d],'y':Y[d]}).groupby('p')[['v','y']].mean().v,
                                             pd.DataFrame({'p':POS[d],'v':RZ[m][d],'y':Y[d]}).groupby('p')[['v','y']].mean().y).statistic]]) for m in MODS]).statistic)
ax.to_csv('final_axes.csv',index=False)
OUT['axes']={k:float(v) for k,v in ax[['ens_pos','ens_edit','oracle_pos','poet_pos','poet_edit']].median().items()}

print()
print('#'*72); print('# TABLE 4: estimability gate (how much of the benchmark can even test the edit axis)'); print('#'*72)
g=[]
for d in ids:
    ok=(np.abs(TDL[d])==1)&np.isfinite(POS[d])
    if ok.sum()<40: continue
    kk=pd.DataFrame({'p':POS[d][ok],'k':np.sign(TDL[d][ok])}).groupby(['p','k']).size()
    g.append(dict(assay=d,med=float(kk.median()),f2=float((kk>=2).mean())))
gd=pd.DataFrame(g)
print('  assays: %d ; median cell occupancy %.2f ; assays with >50%% cells having >=2 reps: %d'%(
   len(gd),gd.med.median(),(gd.f2>0.5).sum()))
OUT['gate']={'n':len(gd),'med_occ':float(gd.med.median()),'n_estimable':int((gd.f2>0.5).sum())}

print()
print('#'*72); print('# TABLE 5: variance decomposition (unweighted vs variant-weighted)'); print('#'*72)
vals=[];wt=[]
for d in ids:
    ok=(np.abs(TDL[d])==1)&np.isfinite(POS[d])
    if ok.sum()<60: continue
    df=pd.DataFrame({'p':POS[d][ok],'y':Y[d][ok]})
    if df.p.nunique()<12: continue
    pm=df.groupby('p')['y'].transform('mean')
    sst=((df.y-df.y.mean())**2).sum()
    if sst<=0: continue
    vals.append(((pm-df.y.mean())**2).sum()/sst); wt.append(len(df))
vals=np.array(vals);wt=np.array(wt)
print('  between-position eta2: unweighted median %.3f | variant-weighted %.3f'%(np.median(vals),np.average(vals,weights=wt)))
OUT['eta2']={'unweighted':float(np.median(vals)),'weighted':float(np.average(vals,weights=wt))}

json.dump(OUT,open('FINAL_NUMBERS.json','w'),indent=2)
print()
print('saved FINAL_NUMBERS.json')
