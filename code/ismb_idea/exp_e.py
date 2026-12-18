# -*- coding: utf-8 -*-
"""DECISIVE: seam geometry on the EDIT axis (the axis where PoET ranks 22/24)."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
from exp_seam import feats_for
import numpy as np, pandas as pd, os, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']

# cache seam features
FEATS={}
for d in ids:
    try:
        F=feats_for(d)
        if F is not None: FEATS[d]=F
    except Exception as e:
        pass

def edit_axis_rho(v,y,pos):
    ok=np.isfinite(v)&np.isfinite(y)&np.isfinite(pos)
    if ok.sum()<60: return None
    df=pd.DataFrame({'pos':pos[ok],'v':v[ok],'y':y[ok]})
    dv=df.v-df.groupby('pos')['v'].transform('mean')
    dy=df.y-df.groupby('pos')['y'].transform('mean')
    if dv.std()<1e-12 or dy.std()<1e-12: return None
    r=spearmanr(dv,dy).statistic
    return r if r==r else None

# seam score: deletion harder when span larger; insertion harder when... use |strain-3.8|
def seam_score(F,d):
    strain=F['seam_strain'].values
    curv=F['curvature'].values
    # for deletion: higher span = harder (negative fitness) -> score = -strain
    dl=DLEN[d]
    sc=np.full(len(dl),np.nan)
    mdel=(dl<-0.5)&np.isfinite(strain); mins=(dl>0.5)&np.isfinite(strain)
    sc[mdel]=-strain[mdel]
    # for insertion: strain is d(i,i+1) ~3.8 baseline; near-ideal backbone gap is EASIER
    sc[mins]=np.abs(strain[mins]-3.8)
    return sc

rows=[]
for d in ids:
    if d not in FEATS: continue
    F=FEATS[d]; y=Y[d]; pos=POS[d]
    ss=seam_score(F,d)
    if np.isfinite(ss).sum()<60: continue
    re_seam=edit_axis_rho(ss,y,pos)
    # best PLM on edit axis
    best=None
    for m in MODS:
        r=edit_axis_rho(RZ[m][d],y,pos)
        if r is None: continue
        if best is None or r>best[0]: best=(r,m)
    ens=edit_axis_rho(np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0),y,pos)
    rows.append(dict(assay=d,seam=re_seam,best_plm=best[0] if best else np.nan,
                     best_model=best[1] if best else None, ens=ens))
r=pd.DataFrame(rows).dropna(subset=['seam','best_plm'])
print('assays with seam + edit axis: %d'%len(r))
print()
print('=== EDIT AXIS (within-position, position effect differenced out) ===')
print('  seam geometry         median rho = %+.4f'%r.seam.median())
print('  best PLM per assay    median rho = %+.4f'%r.best_plm.median())
print('  24-model ensemble     median rho = %+.4f'%r.ens.median())
print()
w=wilcoxon(r.seam,r.best_plm)
print('  seam vs best-PLM: diff=%+.4f p=%.3g wins %d/%d'%((r.seam-r.best_plm).median(),w.pvalue,(r.seam>r.best_plm).sum(),len(r)))
# vs PoET specifically
r2=[]
for d in ids:
    if d not in FEATS: continue
    F=FEATS[d]; ss=seam_score(F,d); pos=POS[d]; y=Y[d]
    if np.isfinite(ss).sum()<60: continue
    a=edit_axis_rho(ss,y,pos); b=edit_axis_rho(RZ['PoET'][d],y,pos)
    if a is None or b is None: continue
    r2.append((a,b))
r2=np.array(r2)
print('  vs PoET (published #1): seam=%+.4f PoET=%+.4f diff=%+.4f wins %d/%d'%(
   np.median(r2[:,0]),np.median(r2[:,1]),np.median(r2[:,0]-r2[:,1]),(r2[:,0]>r2[:,1]).sum(),len(r2)))
print()
r.to_csv('seam_edit_axis.csv',index=False)
print(r.sort_values('seam',ascending=False).head(8).to_string(index=False))
