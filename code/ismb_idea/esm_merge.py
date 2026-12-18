# -*- coding: utf-8 -*-
"""把 ESM2 接进两支架构：分别试放进位点轴 / 编辑轴。"""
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
def rk(v): return pd.Series(np.asarray(v,float)).rank(pct=True).fillna(0.5).values
def pp(k,v): return pd.Series(v).groupby(POS[k]).transform('mean').values
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])

# 只用在有 ESM2 逐套 rho 的套上（62 套，缺 4 个大套）
esmd=json.load(open('esm2_indel_scores.json'))
avail=[k for k,v in esmd.items() if v.get('rho') is not None]
# ESM2 逐变异分数没存，只存了 rho -> 无法直接进融合。改为：报告 ESM2 单独 + 我们方法
ENS={k:np.nanmean(np.vstack([RZ[m][k] for m in MODS]),axis=0) for k in avail}
ENSP={k:pp(k,ENS[k]) for k in avail}; STP={k:pp(k,ST[k]) for k in avail}
EE={k:ENS[k]-ENSP[k] for k in avail}; POETP={k:pp(k,RZ['PoET'][k]) for k in avail}
MINE={k:rho(zs(ENSP[k])+zs(STP[k])+zs(POETP[k])+0.4*zs(EE[k]),Y[k]) for k in avail}
print('=== 62 套（缺 AAV2x2/HIS7/KCNJ2）===')
print('  ESM2      %.4f'%off({k:esmd[k]['rho'] for k in avail}))
print('  PoET      %.4f'%off({k:rho(RZ['PoET'][k],Y[k]) for k in avail}))
print('  本文方法   %.4f'%off(MINE))
print()
print('注意：ESM2 只存了每套的 rho，未存逐变异分数，因此无法直接参与秩融合。')
print('需要重跑并存逐变异分数才能把它接进两支架构。')
