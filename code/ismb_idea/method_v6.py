# -*- coding: utf-8 -*-
"""Can we make the position field itself better? That is where 86% of variance is."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; FR=B['FR']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
TDL={d:-DLEN[d] for d in ids}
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
POETP={d:pospart(d,RZ['PoET'][d]) for d in ids}
ENS_EDIT={d:ENS[d]-ENSP[d] for d in ids}

print('=== position field: use each structure feature separately instead of the 5-mean ===')
SFE=['plddt_flank','plddt_mean','dcent_mean','burial8','contact12']
print('%-44s %s'%('position field','official'))
for f in SFE:
    fp={d:pospart(d,FR[f][d]) for d in ids}
    v={d:zs(ENSP[d])+zs(fp[d])+zs(RZ['PoET'][d])+0.2*zs(ENS_EDIT[d]) for d in ids}
    print('  ENSpos + %-12s + PoETpos'%f, '%.4f'%off({d:rho(v[d],Y[d]) for d in ids}))
# combinations
combos={
 'ENSpos+STpos+PoETpos (v2)':      {d:zs(ENSP[d])+zs(STP[d])+zs(POETP[d]) for d in ids},
 'ENSpos+STpos+PoETfull (v2b)':    {d:zs(ENSP[d])+zs(STP[d])+zs(RZ['PoET'][d]) for d in ids},
 'ENSpos+STpos+PoETfull+ProgenM':  {d:zs(ENSP[d])+zs(STP[d])+zs(RZ['PoET'][d])+zs(pospart(d,RZ['Progen2_medium'][d])) for d in ids},
 'ENSpos*2+STpos+PoETfull':        {d:2*zs(ENSP[d])+zs(STP[d])+zs(RZ['PoET'][d]) for d in ids},
 'ENSpos+STpos*2+PoETfull':        {d:zs(ENSP[d])+2*zs(STP[d])+zs(RZ['PoET'][d]) for d in ids},
 'ENSpos+STpos+PoETfull*2':        {d:zs(ENSP[d])+zs(STP[d])+2*zs(RZ['PoET'][d]) for d in ids},
}
print()
print('=== position-field composition (all with beta=0.2 edit) ===')
best=None
for k,v in combos.items():
    vv={d:rho(zs(v[d])+0.2*zs(ENS_EDIT[d]),Y[d]) for d in ids}
    o=off(vv); print('  %-34s %.4f'%(k,o))
    if best is None or o>best[1]: best=(k,o,vv)
print()
print('BEST:',best[0],round(best[1],4))
# paired vs prior
ref={d:rho(zs(ENS[d])+0.5*zs(ST[d]),Y[d]) for d in ids}
a=[];b=[]
for d in ids:
    if best[2].get(d) is not None and ref.get(d) is not None: a.append(best[2][d]);b.append(ref[d])
a=np.array(a);b=np.array(b)
print('vs prior IndelDx 0.5492: %+.4f p=%.3g wins %d/%d'%(np.median(a-b),wilcoxon(a-b).pvalue,(a>b).sum(),len(a)))
poet={d:rho(RZ['PoET'][d],Y[d]) for d in ids}
a2=[];b2=[]
for d in ids:
    if best[2].get(d) is not None: a2.append(best[2][d]);b2.append(poet[d])
a2=np.array(a2);b2=np.array(b2)
print('vs PoET 0.5169:          %+.4f p=%.3g wins %d/%d'%(np.median(a2-b2),wilcoxon(a2-b2).pvalue,(a2>b2).sum(),len(a2)))
