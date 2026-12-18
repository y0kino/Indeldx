# -*- coding: utf-8 -*-
"""嵌套验证：两模型位点加权是否站得住。"""
import json,pandas as pd,numpy as np,sys
sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import load, build, official
from scipy.stats import spearmanr, wilcoxon
S=load(); Y=S['Y']; B=build(S); RZ=B['RZ']; MODS=S['MODS']; POS=S['POS']; ST=B['ST']; meta=S['meta']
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
both=[k for k in E2 if k in E3 and len(E2[k])==len(Y[k]) and len(E3[k])==len(Y[k])]
A2={k:np.array([x if x is not None else np.nan for x in E2[k]],float) for k in both}
A3={k:np.array([x if x is not None else np.nan for x in E3[k]],float) for k in both}
ENS={k:np.nanmean(np.vstack([RZ[m][k] for m in MODS]),axis=0) for k in both}
ENSP={k:pp(k,ENS[k]) for k in both}; STP={k:pp(k,ST[k]) for k in both}
EE={k:ENS[k]-ENSP[k] for k in both}; POETP={k:pp(k,RZ['PoET'][k]) for k in both}
P2={k:pp(k,A2[k]) for k in both}; P3={k:pp(k,A3[k]) for k in both}
BSE=lambda k: zs(ENSP[k])+zs(STP[k])+zs(POETP[k])+0.4*zs(EE[k])
W2=[0,0.5,1.0,1.5,2.0]; W3=[0,0.5,1.0,1.5,2.0]
G={}
for w2 in W2:
    for w3 in W3:
        for k in both:
            G[(k,w2,w3)]=rho(BSE(k)+w2*zs(P2[k])+w3*zs(P3[k]),Y[k])
keys=[(w2,w3) for w2 in W2 for w3 in W3]
arr=np.array([[G[(k,)+w] if G[(k,)+w] is not None else np.nan for w in keys] for k in both],float)
print('=== 网格：两位点权重（官方口径）===')
print('       '+' '.join('%6.1f'%w3 for w3 in W3))
for i,w2 in enumerate(W2):
    row=[]
    for j,w3 in enumerate(W3):
        row.append('%6.4f'%off({k:G[(k,w2,w3)] for k in both if G[(k,w2,w3)] is not None}))
    print('w2=%.1f '%w2+' '.join(row))
print()
chosen=[];loo={}
for i,k in enumerate(both):
    others=np.delete(arr,i,axis=0); means=np.nanmean(others,axis=0)
    j=int(np.nanargmax(means)); chosen.append(keys[j]); loo[k]=G[(k,)+keys[j]]
from collections import Counter
print('=== 嵌套 LOO ===')
print('  选出权重:',Counter(chosen).most_common(4))
print('  LOO 官方口径 = %.4f'%off(loo))
print('  原方法       = %.4f'%off({k:G[(k,0,0)] for k in both}))
a=np.array([loo[k] for k in both if loo[k] is not None])
b=np.array([G[(k,0,0)] for k in both if G[(k,0,0)] is not None])
n=min(len(a),len(b)); a,b=a[:n],b[:n]
print('  LOO vs 原方法: %+.4f 胜 %d/%d p=%.3g'%(np.median(a-b),(a>b).sum(),n,wilcoxon(a-b).pvalue))
