# -*- coding: utf-8 -*-
"""66 套完整官方口径：有 ESM 分数的套加上 ESM 项，没有的只走原方法。
   这是可以直接和 PoET 的 0.5169 比较的数。"""
import json, pandas as pd, numpy as np, sys
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import load, build, official
from scipy.stats import spearmanr, wilcoxon
S=load(); Y=S['Y']; B=build(S); RZ=B['RZ']; MODS=S['MODS']; POS=S['POS']; ST=B['ST']; meta=S['meta']
ids=S['ids']
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def pp(k,v): return pd.Series(v).groupby(POS[k]).transform('mean').values
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])
E2=json.load(open('esm2_scores_full.json'))
E3=json.load(open('esm3_scores_dell.json'))
ENS={k:np.nanmean(np.vstack([RZ[m][k] for m in MODS]),axis=0) for k in ids}
def base(k):
    e=ENS[k]; ep=pp(k,e); stp=pp(k,ST[k]); poetp=pp(k,RZ['PoET'][k])
    return zs(ep)+zs(stp)+zs(poetp)+0.4*zs(e-ep)
ok2={k for k in E2 if k in Y and len(E2[k])==len(Y[k])}
ok3={k for k in E3 if k in Y and len(E3[k])==len(Y[k])}
print('有 ESM2 逐变异分数: %d 套' % len(ok2))
print('有 ESM3 逐变异分数: %d 套' % len(ok3))

rows=[]
for k in ids:
    v=base(k); tag=[]
    if k in ok2:
        A2=np.array([x if x is not None else np.nan for x in E2[k]],float)
        v=v+1.0*zs(pp(k,A2)); tag.append('E2')
    if k in ok3:
        A3=np.array([x if x is not None else np.nan for x in E3[k]],float)
        v=v+0.5*zs(pp(k,A3)); tag.append('E3')
    rows.append(dict(assay=k, rho=rho(v,Y[k]), rho_base=rho(base(k),Y[k]),
                     rho_poet=rho(RZ['PoET'][k],Y[k]), esm='+'.join(tag) if tag else 'none'))
R=pd.DataFrame(rows)
print()
print('=== 66 套完整官方口径 ===')
print('  PoET (已发表榜一)          %.4f' % off({r.assay:r.rho_poet for r in R.itertuples() if r.rho_poet is not None}))
print('  本文原方法(无ESM)          %.4f' % off({r.assay:r.rho_base for r in R.itertuples() if r.rho_base is not None}))
full={r.assay:r.rho for r in R.itertuples() if r.rho is not None}
print('  本文方法 + ESM             %.4f  (%d 套有 ESM)' % (off(full), len(full)))
print()
print('  ESM 覆盖分布:', R.esm.value_counts().to_dict())
a=np.array([full[r.assay] for r in R.itertuples() if r.assay in full and r.rho_poet is not None])
b=np.array([r.rho_poet for r in R.itertuples() if r.assay in full and r.rho_poet is not None])
print()
print('  vs PoET: 差 %+.4f  胜 %d/%d  p=%.3g' % (
    off(full)-off({r.assay:r.rho_poet for r in R.itertuples() if r.rho_poet is not None}),
    (a>b).sum(), len(a), wilcoxon(a-b).pvalue))
R.to_csv('full66_esm.csv', index=False)
json.dump(dict(poet=off({r.assay:r.rho_poet for r in R.itertuples() if r.rho_poet is not None}),
               base=off({r.assay:r.rho_base for r in R.itertuples() if r.rho_base is not None}),
               with_esm=off(full)), open('FULL66.json','w'), indent=2)
