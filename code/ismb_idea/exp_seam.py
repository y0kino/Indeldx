# -*- coding: utf-8 -*-
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
from seam import read_ca, seam_features, PDB
import numpy as np, pandas as pd, os, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
meta=S['meta']

def feats_for(d):
    """extract seam features for every variant; returns DataFrame aligned to E20 rows"""
    up=meta[d]['UniProt_ID']; pdb=os.path.join(PDB,up+'.pdb')
    if not os.path.exists(pdb): return None
    ca,seq,bf=read_ca(pdb)
    if not ca: return None
    rows=[]
    pos=POS[d]; dlen=DLEN[d]
    for i in range(len(pos)):
        p=int(pos[i]) if np.isfinite(pos[i]) else -1
        dl=dlen[i]
        kind='del' if dl<-0.5 else ('ins' if dl>0.5 else None)
        if kind is None or p<1: rows.append(None); continue
        rows.append(seam_features(ca,seq,bf,p,kind))
    out=[]
    cols=['seam_strain','seam_strain_ratio','curvature','plddt_seam','plddt_drop','d_prev','d_next']
    for r in rows:
        if r is None: out.append({c:np.nan for c in cols})
        else: out.append({c:r.get(c,np.nan) for c in cols})
    return pd.DataFrame(out)

# how many assays get seam features?
ok=[]
for d in ids:
    F=feats_for(d)
    if F is None: continue
    cov=F['seam_strain'].notna().mean()
    ok.append((d,cov))
print('assays with seam coverage: %d/66'%len(ok))
cov=np.array([c for _,c in ok])
print('median coverage %.2f ; assays >80%%: %d'%(np.median(cov),(cov>0.8).sum()))
np.save('seam_cov.npy',np.array([[d,c] for d,c in ok],dtype=object),allow_pickle=True)
