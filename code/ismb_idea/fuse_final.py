# -*- coding: utf-8 -*-
"""最终融合：ESM2 + ESM3 接进两支架构。"""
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
print('ESM2 & ESM3 都有逐变异分数的套数:',len(both))
A2={k:np.array([x if x is not None else np.nan for x in E2[k]],float) for k in both}
A3={k:np.array([x if x is not None else np.nan for x in E3[k]],float) for k in both}
ENS={k:np.nanmean(np.vstack([RZ[m][k] for m in MODS]),axis=0) for k in both}
ENSP={k:pp(k,ENS[k]) for k in both}; STP={k:pp(k,ST[k]) for k in both}
EE={k:ENS[k]-ENSP[k] for k in both}; POETP={k:pp(k,RZ['PoET'][k]) for k in both}
P2={k:pp(k,A2[k]) for k in both}; P3={k:pp(k,A3[k]) for k in both}
E3E={k:A3[k]-P3[k] for k in both}; E2E={k:A2[k]-P2[k] for k in both}
BSE=lambda k: zs(ENSP[k])+zs(STP[k])+zs(POETP[k])+0.4*zs(EE[k])
cfgs={
 '原方法':lambda k:BSE(k),
 '+1.0 ESM2位点':lambda k:BSE(k)+1.0*zs(P2[k]),
 '+1.0 ESM3位点':lambda k:BSE(k)+1.0*zs(P3[k]),
 '+1.0 ESM2 +1.0 ESM3位点':lambda k:BSE(k)+1.0*zs(P2[k])+1.0*zs(P3[k]),
 '+两位点 +0.4 ESM2编辑':lambda k:BSE(k)+1.0*zs(P2[k])+1.0*zs(P3[k])+0.4*zs(E2E[k]),
 '+两位点 +0.4 ESM3编辑':lambda k:BSE(k)+1.0*zs(P2[k])+1.0*zs(P3[k])+0.4*zs(E3E[k]),
 '+两位点 +0.3两者编辑':lambda k:BSE(k)+1.0*zs(P2[k])+1.0*zs(P3[k])+0.3*zs(E2E[k])+0.3*zs(E3E[k]),
}
print()
print('=== %d 套共同可比（官方口径）==='%len(both))
res={}
for nm,fn in cfgs.items():
    o=off({k:rho(fn(k),Y[k]) for k in both}); res[nm]=o
    print('  %-28s %.4f'%(nm,o))
print()
best_nm=max(res,key=res.get)
a=np.array([rho(cfgs[best_nm](k),Y[k]) for k in both])
b=np.array([rho(BSE(k),Y[k]) for k in both])
ok=np.isfinite(a)&np.isfinite(b)
print('最优 [%s] vs 原方法: %+.4f 胜 %d/%d p=%.3g'%(best_nm,np.median(a[ok]-b[ok]),
  (a[ok]>b[ok]).sum(),ok.sum(),wilcoxon(a[ok]-b[ok]).pvalue))
# 参考
print()
print('  同套 PoET    %.4f'%off({k:rho(RZ['PoET'][k],Y[k]) for k in both}))
print('  同套 ESM2    %.4f'%off({k:rho(A2[k],Y[k]) for k in both}))
print('  同套 ESM3    %.4f'%off({k:rho(A3[k],Y[k]) for k in both}))
json.dump(res,open('FINAL_FUSE.json','w'),indent=2)
