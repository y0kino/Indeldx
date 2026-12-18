# -*- coding: utf-8 -*-
"""HONEST TEST: nested-LOO over (which extra model, beta) so nothing is tuned on test."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def pospart(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
ENSP={d:pospart(d,ENS[d]) for d in ids}
STP={d:pospart(d,ST[d]) for d in ids}
ENS_EDIT={d:ENS[d]-ENSP[d] for d in ids}
EXTRAS=['PoET','Progen2_medium','Progen2_base','RITA_l','Tranception_M_no_retrieval','RITA_xl','Progen2_large','Progen2_small','Tranception_L_no_retrieval']
EXF={m:{d:pospart(d,RZ[m][d]) for d in ids} for m in EXTRAS}
EXFULL={m:{d:RZ[m][d] for d in ids} for m in EXTRAS}
BETAS=[0.0,0.1,0.2,0.25,0.3,0.4]
CANDS=[('none',None,'pos'),('none',None,'full')]
for m in EXTRAS:
    CANDS.append((m,m,'pos')); CANDS.append((m,m,'full'))

# cache per-assay score for every config
sc={}
for d in ids:
    for name,m,mode in CANDS:
        base=zs(ENSP[d])+zs(STP[d])
        if m is not None:
            base=base+zs((EXF if mode=='pos' else EXFULL)[m][d])
        for b in BETAS:
            sc[(d,name,mode,b)]=rho(base+b*zs(ENS_EDIT[d]),Y[d])

print('=== nested LOO over (extra model, beta) ===')
best_cfg={}
for d in ids:
    best=None
    for name,m,mode in CANDS:
        for b in BETAS:
            vals=np.array([sc[(x,name,mode,b)] if sc[(x,name,mode,b)] is not None else np.nan for x in ids if x!=d],float)
            mu=np.nanmean(vals)
            if best is None or mu>best[0]: best=(mu,(name,mode,b))
    best_cfg[d]=best[1]
loo={d:sc[(d,)+best_cfg[d]] for d in ids}
from collections import Counter
print('  choices:',Counter(best_cfg.values()).most_common(5))
print('  NESTED-LOO official = %.4f'%off(loo))
print()
print('=== fixed configs for reference ===')
for nm,cfg in [('ENSpos+STpos+PoETpos b.2',('PoET','pos',0.2)),
               ('ENSpos+STpos+PoETfull b.2',('PoET','full',0.2)),
               ('ENSpos+STpos+ProgenMpos b.2',('Progen2_medium','pos',0.2)),
               ('ENSpos+STpos+PoETpos b.4',('PoET','pos',0.4)),
               ('no extra, b.2',('none','pos',0.2))]:
    print('  %-30s %.4f'%(nm,off({d:sc[(d,)+cfg] for d in ids})))
print()
ref={d:rho(zs(ENS[d])+0.5*zs(ST[d]),Y[d]) for d in ids}
a=[];b=[]
for d in ids:
    if loo.get(d) is not None and ref.get(d) is not None: a.append(loo[d]);b.append(ref[d])
a=np.array(a);b=np.array(b)
print('nested-LOO vs prior IndelDx: %+.4f p=%.3g wins %d/%d'%(np.median(a-b),wilcoxon(a-b).pvalue,(a>b).sum(),len(a)))
poet={d:rho(RZ['PoET'][d],Y[d]) for d in ids}
a2=[];b2=[]
for d in ids:
    if loo.get(d) is not None: a2.append(loo[d]);b2.append(poet[d])
print('nested-LOO vs PoET:          %+.4f p=%.3g wins %d/%d'%(np.median(np.array(a2)-np.array(b2)),wilcoxon(np.array(a2)-np.array(b2)).pvalue,(np.array(a2)>np.array(b2)).sum(),len(a2)))
json.dump({'nested_loo':float(off(loo)),'choices':{str(k):v for k,v in Counter(best_cfg.values()).items()}},open('V2_NESTED.json','w'),indent=2)
