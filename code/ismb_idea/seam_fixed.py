# -*- coding: utf-8 -*-
"""Seam geometry with the CORRECT dlen sign. Compare against the ensemble (fair baseline)."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
from seam import read_ca, seam_features, PDB
import numpy as np, pandas as pd, os, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']; meta=S['meta']
TDL={d:-DLEN[d] for d in ids}    # TRUE: >0 insertion, <0 deletion  (bug fixed)
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def edit_rho(v,y,pos):
    ok=np.isfinite(v)&np.isfinite(y)&np.isfinite(pos)
    if ok.sum()<60: return None
    df=pd.DataFrame({'p':pos[ok],'v':v[ok],'y':y[ok]})
    dv=df.v-df.groupby('p')['v'].transform('mean'); dy=df.y-df.groupby('p')['y'].transform('mean')
    if dv.std()<1e-12 or dy.std()<1e-12: return None
    r=spearmanr(dv,dy).statistic; return r if r==r else None

rows=[]
for d in ids:
    up=meta[d]['UniProt_ID']; pdb=os.path.join(PDB,up+'.pdb')
    if not os.path.exists(pdb): continue
    ca,seq,bf=read_ca(pdb)
    if not ca: continue
    pos=POS[d]; tdl=TDL[d]
    ss=np.full(len(pos),np.nan)
    for i in range(len(pos)):
        p=pos[i]
        if not np.isfinite(p) or abs(tdl[i])!=1: continue
        # TRUE semantics: tdl<0 = deletion of residue at p; tdl>0 = insertion
        kind='del' if tdl[i]<0 else 'ins'
        f=seam_features(ca,seq,bf,int(p),kind)
        if f is None: continue
        ss[i]=f.get('seam_strain_ratio',np.nan)
    if np.isfinite(ss).sum()<60: continue
    e=edit_rho(ss,Y[d],pos)
    em=edit_rho(ENS[d],Y[d],pos)
    if e is None or em is None: continue
    rows.append(dict(assay=d,seam_edit=e,ens_edit=em,n=int(np.isfinite(ss).sum())))
t=pd.DataFrame(rows)
print('=== seam geometry on the EDIT axis, sign FIXED, vs a FAIR baseline (ENS) ===')
print('  assays: %d'%len(t))
print('  seam geometry  median rho = %+.4f'%t.seam_edit.median())
print('  24-model ENS   median rho = %+.4f'%t.ens_edit.median())
print('  seam beats ENS in %d/%d assays'%((t.seam_edit>t.ens_edit).sum(),len(t)))
print('  Wilcoxon seam vs ENS: p=%.3g'%wilcoxon(t.seam_edit,t.ens_edit).pvalue)
print()
print('  => VERDICT:', 'seam FAILS' if t.seam_edit.median()<t.ens_edit.median() else 'seam WINS')
t.to_csv('seam_fixed.csv',index=False)
