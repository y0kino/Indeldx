# -*- coding: utf-8 -*-
"""Can we claim SOTA? Quantify exactly what is and is not supported."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; meta=S['meta']
rng=np.random.default_rng(2026)
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def pp(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
ENSP={d:pp(d,ENS[d]) for d in ids}; STP={d:pp(d,ST[d]) for d in ids}
POETP={d:pp(d,RZ['PoET'][d]) for d in ids}; EE={d:ENS[d]-ENSP[d] for d in ids}
METH={d:rho(zs(ENSP[d])+zs(STP[d])+zs(POETP[d])+0.4*zs(EE[d]),Y[d]) for d in ids}
BESTFIX={d:rho(zs(ENSP[d])+zs(STP[d])+zs(RZ['PoET'][d])+0.2*zs(EE[d]),Y[d]) for d in ids}
POET={d:rho(RZ['PoET'][d],Y[d]) for d in ids}
ENSO={d:rho(ENS[d],Y[d]) for d in ids}
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])

print('='*66)
print('A. 官方口径总账')
print('='*66)
for nm,vd in [('PoET (官方榜一)',POET),('24模型集成',ENSO),('本文方法(嵌套)',METH),('本文方法(选过,best-fixed)',BESTFIX)]:
    print('  %-26s %.4f'%(nm,off(vd)))
gap=off(METH)-off(POET)
print('  官方口径差 (本文 - PoET) = %+.4f'%gap)

print()
print('='*66)
print('B. 配对自助：官方口径差的置信区间（重采样 assay）')
print('='*66)
keys=[d for d in ids if METH.get(d) is not None and POET.get(d) is not None]
diffs=[]
for _ in range(500):
    pick=[keys[i] for i in rng.integers(0,len(keys),len(keys))]
    sub_meta={k:meta[k] for k in pick}
    a=official({k:METH[k] for k in pick},sub_meta)
    b=official({k:POET[k] for k in pick},sub_meta)
    diffs.append(a-b)
diffs=np.array(diffs)
print('  中位 %+.4f  95%% CI [%+.4f, %+.4f]  P(>0)=%.3f'%(
  np.median(diffs),np.percentile(diffs,2.5),np.percentile(diffs,97.5),(diffs>0).mean()))

print()
print('='*66)
print('C. 分家族：增益是普遍的还是被少数套撑起的')
print('='*66)
def fam(d):
    if 'Tsuboyama' in d: return 'Tsuboyama(52)'
    if 'CAPSD_AAV2S' in d: return 'AAV2(2)'
    if 'BLAT' in d: return 'BLAT(1)'
    if 'A4_HUMAN' in d: return 'A4(1)'
    return 'other(10)'
rows=[dict(assay=d,family=fam(d),poet=POET[d],meth=METH[d],delta=METH[d]-POET[d],
           n=len(Y[d])) for d in keys]
fd=pd.DataFrame(rows)
print(fd.groupby('family').agg(n_asm=('assay','size'),n_var=('n','sum'),
  poet=('poet','median'),meth=('meth','median'),delta=('delta','median')).round(3).to_string())
print()
print('  逐套: 本文胜 PoET 的套数 %d/%d'%((fd.delta>0).sum(),len(fd)))
print('  逐套 delta: 中位 %+.3f  q10 %+.3f  q90 %+.3f  最差 %+.3f'%(
  fd.delta.median(),fd.delta.quantile(.1),fd.delta.quantile(.9),fd.delta.min()))

print()
print('='*66)
print('D. 敏感性：去掉最大的 3 套（AAV2 x2 + BLAT）还成立吗')
print('='*66)
big=['CAPSD_AAV2S_Sinai_2021_designed_indels','CAPSD_AAV2S_Sinai_2021_library_indels','BLAT_ECOLX_Gonzalez_2019_indels']
keep=[d for d in keys if d not in big]
sm={k:meta[k] for k in keep}
print('  保留 %d 套：PoET %.4f  本文 %.4f  差 %+.4f'%(len(keep),
  official({k:POET[k] for k in keep},sm),official({k:METH[k] for k in keep},sm),
  official({k:METH[k] for k in keep},sm)-official({k:POET[k] for k in keep},sm)))
# and AAV2 only
aa=[d for d in keys if 'CAPSD_AAV2S' in d]
print('  仅 AAV2 两套：PoET %.4f  本文 %.4f'%(np.mean([POET[d] for d in aa]),np.mean([METH[d] for d in aa])))

print()
print('='*66)
print('E. 信息量对照：我们比 PoET 多用了什么')
print('='*66)
print('  ENS 单用(无结构)          %.4f'%off(ENSO))
print('  ENS + 结构位点(ST)        %.4f'%off({d:rho(zs(ENS[d])+zs(STP[d]),Y[d]) for d in ids}))
print('  ENS位点+ST位点(纯位点场)   %.4f'%off({d:rho(zs(ENSP[d])+zs(STP[d]),Y[d]) for d in ids}))
print('  + PoET位点                %.4f'%off({d:rho(zs(ENSP[d])+zs(STP[d])+zs(POETP[d]),Y[d]) for d in ids}))
json.dump(dict(official_gap=float(gap),boot=dict(med=float(np.median(diffs)),
  lo=float(np.percentile(diffs,2.5)),hi=float(np.percentile(diffs,97.5)),
  p_pos=float((diffs>0).mean())),
  n_beat=int((fd.delta>0).sum()),n_total=int(len(fd))),open('SOTA_CHECK.json','w'),indent=2)
