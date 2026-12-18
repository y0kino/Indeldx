# -*- coding: utf-8 -*-
"""66 套完整口径下的嵌套验证 + 自助区间。"""
import json, pandas as pd, numpy as np, sys
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import load, build, official
from scipy.stats import spearmanr, wilcoxon
S=load(); Y=S['Y']; B=build(S); RZ=B['RZ']; MODS=S['MODS']; POS=S['POS']; ST=B['ST']; meta=S['meta']
ids=S['ids']; rng=np.random.default_rng(2026)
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
E2=json.load(open('esm2_scores_full.json')); E3=json.load(open('esm3_scores_dell.json'))
ENS={k:np.nanmean(np.vstack([RZ[m][k] for m in MODS]),axis=0) for k in ids}
def base(k):
    e=ENS[k]; ep=pp(k,e)
    return zs(ep)+zs(pp(k,ST[k]))+zs(pp(k,RZ['PoET'][k]))+0.4*zs(e-ep)
ok2={k for k in E2 if k in Y and len(E2[k])==len(Y[k])}
ok3={k for k in E3 if k in Y and len(E3[k])==len(Y[k])}
A2={k:np.array([x if x is not None else np.nan for x in E2[k]],float) for k in ok2}
A3={k:np.array([x if x is not None else np.nan for x in E3[k]],float) for k in ok3}
W2=[0,0.5,1.0,1.5]; W3=[0,0.25,0.5,0.75]
def score(k,w2,w3):
    v=base(k)
    if k in ok2: v=v+w2*zs(pp(k,A2[k]))
    if k in ok3: v=v+w3*zs(pp(k,A3[k]))
    return rho(v,Y[k])
G={}
for w2 in W2:
    for w3 in W3:
        for k in ids: G[(k,w2,w3)]=score(k,w2,w3)
keys=[(w2,w3) for w2 in W2 for w3 in W3]
arr=np.array([[G[(k,)+w] if G[(k,)+w] is not None else np.nan for w in keys] for k in ids],float)
print('=== 66 套网格（官方口径）===')
print('        '+' '.join('%7.2f'%w3 for w3 in W3))
for i,w2 in enumerate(W2):
    print('w2=%.2f '%w2+' '.join('%7.4f'%off({k:G[(k,w2,w3)] for k in ids if G[(k,w2,w3)] is not None}) for w3 in W3))
print()
chosen=[];loo={}
for i,k in enumerate(ids):
    others=np.delete(arr,i,axis=0); means=np.nanmean(others,axis=0)
    j=int(np.nanargmax(means)); chosen.append(keys[j]); loo[k]=G[(k,)+keys[j]]
from collections import Counter
print('=== 嵌套 LOO（66 套）===')
print('  选出权重:',Counter(chosen).most_common(3))
print('  LOO 官方口径 = %.4f'%off(loo))
poet={k:rho(RZ['PoET'][k],Y[k]) for k in ids}
print('  PoET         = %.4f'%off(poet))
# 自助
diff=[]
for _ in range(300):
    pick=[ids[i] for i in rng.integers(0,len(ids),len(ids))]
    sm={k:meta[k] for k in pick}
    a=official({k:loo[k] for k in pick if loo[k] is not None},sm)
    b=official({k:poet[k] for k in pick if poet[k] is not None},sm)
    diff.append(a-b)
diff=np.array(diff)
print()
print('  自助(300次) LOO - PoET: 中位 %+.4f  95%%区间 [%+.4f, %+.4f]  P(>0)=%.3f'%(
  np.median(diff),np.percentile(diff,2.5),np.percentile(diff,97.5),(diff>0).mean()))
json.dump(dict(loo=float(off(loo)),poet=float(off(poet)),
  boot=dict(med=float(np.median(diff)),lo=float(np.percentile(diff,2.5)),
            hi=float(np.percentile(diff,97.5)),p=float((diff>0).mean())),
  chosen={str(k):v for k,v in Counter(chosen).items()}), open('NEST66.json','w'), indent=2)
