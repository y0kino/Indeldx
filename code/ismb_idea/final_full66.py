# -*- coding: utf-8 -*-
"""66 套完整口径：ESM2 能否把方法推到新高。"""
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
BIG=json.load(open('esm2_big.json'))
# 小套：有逐变异分数 -> 可融合；大套：只有整体 rho -> 只用于报告 ESM2 自身
small=[k for k in ESM if len(ESM[k])==len(Y[k]) and k in Y]
E={k:np.array([np.nan if x is None else x for x in ESM[k]],float) for k in small}
ENS={k:np.nanmean(np.vstack([RZ[m][k] for m in MODS]),axis=0) for k in small}
ENSP={k:pp(k,ENS[k]) for k in small}; STP={k:pp(k,ST[k]) for k in small}
EE={k:ENS[k]-ENSP[k] for k in small}; POETP={k:pp(k,RZ['PoET'][k]) for k in small}
EP={k:pp(k,E[k]) for k in small}
BSE=lambda k: zs(ENSP[k])+zs(STP[k])+zs(POETP[k])+0.4*zs(EE[k])
print('=== A. 可融合的 %d 套（有小套逐变异分数）==='%len(small))
for nm,fn in [('原方法',lambda k:BSE(k)),
              ('+1.0*ESM2位点',lambda k:BSE(k)+1.0*zs(EP[k])),
              ('+1.0*ESM2位点+0.2编辑',lambda k:BSE(k)+1.0*zs(EP[k])+0.2*zs(E[k]-EP[k]))]:
    print('  %-22s %.4f'%(nm,off({k:rho(fn(k),Y[k]) for k in small})))
print()
print('=== B. ESM2 自身在全部套上（含大套 rho）===')
esm_all=dict(esm_all={})
esm_rho={k:v['rho'] for k,v in BIG.items()}
for k in small: esm_rho[k]=rho(E[k],Y[k])
esm_rho={k:v for k,v in esm_rho.items() if v is not None}
print('  ESM2 覆盖 %d/66 套, 官方口径 %.4f'%(len(esm_rho),off(esm_rho)))
print('  PoET  同 %d 套上 %.4f'%(len(esm_rho),off({k:rho(RZ['PoET'][k],Y[k]) for k in esm_rho})))
print('  本文原方法 同套上 %.4f'%off({k:rho(BSE(k),Y[k]) for k in esm_rho if k in small}))
