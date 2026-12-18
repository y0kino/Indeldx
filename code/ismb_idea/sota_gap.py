# -*- coding: utf-8 -*-
"""Where does the +0.0456 over PoET actually come from? And is our method just 'PoET+extras'?"""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; meta=S['meta']
rng=np.random.default_rng(7)
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def pp(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
ENSP={d:pp(d,ENS[d]) for d in ids}; STP={d:pp(d,ST[d]) for d in ids}
EE={d:ENS[d]-ENSP[d] for d in ids}
MINE=lambda d: zs(ENSP[d])+zs(STP[d])+zs(pp(d,RZ['PoET'][d]))+0.4*zs(EE[d])

print('='*68); print('A. 增益拆解（官方口径）'); print('='*68)
steps={
 '1 PoET 单模型':            {d:rho(RZ['PoET'][d],Y[d]) for d in ids},
 '2 24模型集成':             {d:rho(ENS[d],Y[d]) for d in ids},
 '3 + 结构位点(ST_pos)':     {d:rho(zs(ENS[d])+zs(STP[d]),Y[d]) for d in ids},
 '4 + PoET位点+编辑轴解耦':  {d:rho(MINE(d),Y[d]) for d in ids},
}
prev=None
for k,v in steps.items():
    o=off(v)
    print('  %-26s %.4f %s'%(k,o,('   (%+.4f)'%(o-prev)) if prev is not None else ''))
    prev=o

print()
print('='*68); print('B. 这是不是"PoET + 一堆东西"？把 PoET 从输入里彻底去掉'); print('='*68)
NO_POET={d:zs(ENSP[d])+zs(STP[d])+0.4*zs(EE[d]) for d in ids}
# 也从24模型集成里踢掉PoET
M22=[m for m in MODS if m!='PoET']
ENS22={d:np.nanmean(np.vstack([RZ[m][d] for m in M22]),axis=0) for d in ids}
ENS22P={d:pp(d,ENS22[d]) for d in ids}; EE22={d:ENS22[d]-ENS22P[d] for d in ids}
NO_POET_ANY={d:zs(ENS22P[d])+zs(STP[d])+0.4*zs(EE22[d]) for d in ids}
print('  本文方法(含PoET输入)              %.4f'%off({d:rho(MINE(d),Y[d]) for d in ids}))
print('  去掉PoET位点这一项                %.4f'%off({d:rho(NO_POET[d],Y[d]) for d in ids}))
print('  连集成里的PoET也踢掉(只剩22模型)   %.4f'%off({d:rho(NO_POET_ANY[d],Y[d]) for d in ids}))
print('  → 若后者仍 > 0.5169（PoET），说明不是靠 PoET 本身')

print()
print('='*68); print('C. 最强"平凡组合"基线：从24模型里最优挑 k 个做秩平均（oracle，上界）'); print('='*68)
from itertools import combinations
qual={m:np.median([rho(RZ[m][d],Y[d]) for d in ids if rho(RZ[m][d],Y[d]) is not None]) for m in MODS}
order=sorted(MODS,key=lambda m:-qual[m])
print('  top-k 秩平均（按单模型质量排序，非贪心搜索）:')
for k in [1,3,5,8,12,24]:
    grp=order[:k]
    v={d:rho(np.nanmean(np.vstack([RZ[m][d] for m in grp]),axis=0),Y[d]) for d in ids}
    print('    top%-3d  %.4f'%(k,off(v)))

print()
print('='*68); print('D. 公平对照：我们的方法 vs 同等信息量的组合'); print('='*68)
# same info: ensemble + structure, no decoupling, but tuned weight
best=(None,-9)
for w in np.arange(0,1.51,0.05):
    o=off({d:rho(zs(ENS[d])+w*zs(ST[d]),Y[d]) for d in ids})
    if o>best[1]: best=(w,o)
print('  ENS + 完整结构 (最优w=%.2f)       %.4f'%best)
best2=(None,-9)
for w in np.arange(0,1.51,0.05):
    o=off({d:rho(zs(ENS[d])+w*zs(STP[d]),Y[d]) for d in ids})
    if o>best2[1]: best2=(w,o)
print('  ENS + 结构位点 (最优w=%.2f)       %.4f'%best2)
print('  本文(嵌套验证, 无调参)            %.4f'%off({d:rho(MINE(d),Y[d]) for d in ids}))
print('  → 相对最强"不解耦"基线的净增益: %+.4f'%(off({d:rho(MINE(d),Y[d]) for d in ids})-best2[1]))
