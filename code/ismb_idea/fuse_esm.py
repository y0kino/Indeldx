# -*- coding: utf-8 -*-
"""核心实验：把 ESM2 放进两支架构的哪一支更好？"""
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
print('可用套数:',len(avail))
E={k:np.array([np.nan if x is None else x for x in ESM[k]],float) for k in avail}
ENS={k:np.nanmean(np.vstack([RZ[m][k] for m in MODS]),axis=0) for k in avail}
ENSP={k:pp(k,ENS[k]) for k in avail}; STP={k:pp(k,ST[k]) for k in avail}
EE={k:ENS[k]-ENSP[k] for k in avail}; POETP={k:pp(k,RZ['PoET'][k]) for k in avail}
EP={k:pp(k,E[k]) for k in avail}; EE_esm={k:E[k]-EP[k] for k in avail}

base=lambda k: zs(ENSP[k])+zs(STP[k])+zs(POETP[k])+0.4*zs(EE[k])
print()
print('=== 基准 ===')
print('  本文方法(原)            %.4f'%off({k:rho(base(k),Y[k]) for k in avail}))
print('  ESM2 单独               %.4f'%off({k:rho(E[k],Y[k]) for k in avail}))
print('  PoET                    %.4f'%off({k:rho(RZ['PoET'][k],Y[k]) for k in avail}))
print()
print('=== 加进位点轴 ===')
for w in [0.3,0.5,0.7,1.0]:
    v={k:base(k)+w*zs(EP[k]) for k in avail}
    print('  + %.1f * ESM2位点       %.4f'%(w,off({k:rho(v[k],Y[k]) for k in avail})))
print()
print('=== 加进编辑轴 ===')
for w in [0.2,0.4,0.6,0.8]:
    v={k:base(k)+w*zs(EE_esm[k]) for k in avail}
    print('  + %.1f * ESM2编辑       %.4f'%(w,off({k:rho(v[k],Y[k]) for k in avail})))
print()
print('=== 两支都加（位点0.5 / 编辑0.3）===')
v={k:base(k)+0.5*zs(EP[k])+0.3*zs(EE_esm[k]) for k in avail}
o=off({k:rho(v[k],Y[k]) for k in avail}); print('  %.4f'%o)
print()
print('=== ESM2 替换掉集成（看它能否独立撑起位点轴）===')
v2={k:zs(EP[k])+zs(STP[k])+zs(POETP[k])+0.4*zs(EE_esm[k]) for k in avail}
print('  ESM2位点+ST位点+PoET位点+0.4*ESM2编辑 = %.4f'%off({k:rho(v2[k],Y[k]) for k in avail}))
