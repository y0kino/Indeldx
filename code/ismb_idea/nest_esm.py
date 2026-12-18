# -*- coding: utf-8 -*-
"""嵌套验证：ESM2 位点权重是否真实，还是同一批数据上调出来的。"""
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
ESM=json.load(open('esm2_scores_full.json'))
avail=[k for k in ESM if len(ESM[k])==len(Y[k]) and k in Y]
E={k:np.array([np.nan if x is None else x for x in ESM[k]],float) for k in avail}
ENS={k:np.nanmean(np.vstack([RZ[m][k] for m in MODS]),axis=0) for k in avail}
ENSP={k:pp(k,ENS[k]) for k in avail}; STP={k:pp(k,ST[k]) for k in avail}
EE={k:ENS[k]-ENSP[k] for k in avail}; POETP={k:pp(k,RZ['PoET'][k]) for k in avail}
EP={k:pp(k,E[k]) for k in avail}
BSE=lambda k: zs(ENSP[k])+zs(STP[k])+zs(POETP[k])+0.4*zs(EE[k])
GRID=[0,0.2,0.4,0.6,0.8,1.0,1.2,1.5,2.0]
# 预计算每个 (assay, w) 的逐套 rho
G={}
for w in GRID:
    for k in avail:
        G[(k,w)]=rho(BSE(k)+w*zs(EP[k]),Y[k])
arr=np.array([[G[(k,w)] if G[(k,w)] is not None else np.nan for w in GRID] for k in avail],float)
print('=== 全网格（在同一批 %d 套上，看趋势）==='%len(avail))
for j,w in enumerate(GRID):
    col=arr[:,j]; print('  w=%.1f  官方口径 %.4f'%(w,off({k:G[(k,w)] for k in avail})))
print()
# 嵌套 LOO：留一套，在其余上选 w
chosen=[];loo={}
for i,k in enumerate(avail):
    others=np.delete(arr,i,axis=0)
    means=np.nanmean(others,axis=0)
    j=int(np.nanargmax(means))
    chosen.append(GRID[j]); loo[k]=G[(k,GRID[j])]
from collections import Counter
print('=== 嵌套 LOO ===')
print('  选出的 w:',Counter(chosen).most_common())
print('  LOO 官方口径 = %.4f'%off(loo))
print('  固定 w=1.0   = %.4f'%off({k:G[(k,1.0)] for k in avail}))
print('  原方法(w=0)  = %.4f'%off({k:G[(k,0)] for k in avail}))
print()
a=np.array([loo[k] for k in avail if loo[k] is not None])
b=np.array([G[(k,0)] for k in avail if G[(k,0)] is not None])
n=min(len(a),len(b)); a,b=a[:n],b[:n]
dv=a-b
print('  LOO vs 原方法: 中位 %+.4f 胜 %d/%d p=%.3g'%(np.median(dv),(dv>0).sum(),len(dv),wilcoxon(dv).pvalue))
