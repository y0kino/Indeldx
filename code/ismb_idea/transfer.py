# -*- coding: utf-8 -*-
"""Q4: can substitution tolerance predict indel position effect? with swap-source control."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, os, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; POS=S['POS']; DLEN=S['DLEN']; RZ=B['RZ']; MODS=S['MODS']; meta=S['meta']
TDL={d:-DLEN[d] for d in ids}
DS=r'D:\protein_datasets\proteingym\extracted\DMS_ProteinGym_substitutions'
ms=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_substitutions.csv')
def parse_sub(wt,mut):
    if len(mut)!=len(wt): return None
    d=[i for i in range(len(wt)) if wt[i]!=mut[i]]
    return d[0] if len(d)==1 else None
def subst_field(up):
    rows=ms[ms.UniProt_ID==up]
    if len(rows)==0: return None
    r=rows.iloc[0]; p=os.path.join(DS,r.DMS_id+'.csv')
    if not os.path.exists(p): return None
    d=pd.read_csv(p); wt=r.target_seq
    f={}
    col='mutated_sequence'
    for m,y in zip(d[col],d.DMS_score):
        i=parse_sub(wt,m)
        if i is not None: f.setdefault(i,[]).append(y)
    return {k:np.mean(v) for k,v in f.items()}, r.selection_type, r.first_author if hasattr(r,'first_author') else None

print('=== A. substitution position field -> indel position effect ===')
recs=[]
for d_ in ids:
    ok=(np.abs(TDL[d_])==1)&np.isfinite(POS[d_])
    if ok.sum()<60: continue
    up=meta[d_]['UniProt_ID']
    got=subst_field(up)
    if got is None: continue
    sf,st,fa=got
    indel_f=pd.Series(Y[d_][ok]).groupby(POS[d_][ok]).mean()
    # match: E20 pos is 0-based index into target_seq; substitution parsed index is 0-based too
    common=[p for p in indel_f.index if p in sf]
    if len(common)<15: continue
    a=[sf[p] for p in common]; b=[indel_f[p] for p in common]
    if np.std(a)<1e-12 or np.std(b)<1e-12: continue
    # model position field for comparison
    mf=pd.Series(np.nanmean(np.vstack([RZ[m][d_] for m in MODS]),axis=0)[ok]).groupby(POS[d_][ok]).mean()
    mc=[p for p in common if p in mf.index]
    a2=[sf[p] for p in mc]; b2=[indel_f[p] for p in mc]; m2=[mf[p] for p in mc]
    r_model=spearmanr(m2,b2).statistic if len(mc)>15 and np.std(m2)>1e-12 else np.nan
    recs.append(dict(assay=d_,n=len(common),rho_subst=spearmanr(a,b).statistic,
        rho_model=r_model,same_assay=st))
t=pd.DataFrame(recs)
print('  assays with matched substitution data: %d'%len(t))
print('  substitution field -> indel: median rho %.3f'%t.rho_subst.median())
print('  model    position field -> indel: median rho %.3f'%t.rho_model.median())
print('  frac where model beats substitution: %.2f'%(t.rho_model>t.rho_subst).mean())
print()
print('=== B. SWAP-SOURCE control: substitution field of a DIFFERENT protein ===')
rng=np.random.default_rng(5)
uds=[u for u in set(meta[d_]['UniProt_ID'] for d_ in t.assay)]
sf_cache={}
for u in uds:
    g=subst_field(u)
    if g is not None: sf_cache[u]=g[0]
sw=[]
for r in t.itertuples():
    up=meta[r.assay]['UniProt_ID']
    d_=r.assay; ok=(np.abs(TDL[d_])==1)&np.isfinite(POS[d_])
    indel_f=pd.Series(Y[d_][ok]).groupby(POS[d_][ok]).mean()
    other=[u for u in sf_cache if u!=up]
    if not other: continue
    oth=sf_cache[rng.choice(other)]
    common=[p for p in indel_f.index if p in oth]
    if len(common)<15: continue
    a=[oth[p] for p in common]; b=[indel_f[p] for p in common]
    if np.std(a)<1e-12 or np.std(b)<1e-12: continue
    sw.append(spearmanr(a,b).statistic)
print('  swapped-source: median rho %.3f (n=%d)'%(np.median(sw),len(sw)))
print('  => true-source %.3f vs swapped %.3f'%(t.rho_subst.median(),np.median(sw)))
t.to_csv('final_transfer.csv',index=False)
