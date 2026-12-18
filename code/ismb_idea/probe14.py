import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
FIVE=['plddt_flank','plddt_mean','dcent_mean','burial8','contact12']
SIGN_EMP={'plddt_flank':-1,'plddt_mean':-1,'dcent_mean':+1,'burial8':-1,'contact12':-1}
def R(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<8 or np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
    return spearmanr(a,b).correlation
for name,SIGN in [('documented',{k:+1 for k in FIVE}),('measured',SIGN_EMP)]:
    vals=[]; skipped=[]
    for a in F:
        arr=pd.DataFrame(F[a]); y=arr.y.values
        parts=[]
        for c in FIVE:
            v=arr[c].values.astype(float)
            if np.nanstd(v)<1e-9: continue
            parts.append(SIGN[c]*pd.Series(v).rank(pct=True).values)
        if not parts: skipped.append(a); continue
        st=pd.Series(np.nanmean(np.vstack(parts),axis=0)).rank(pct=True).values
        r=R(st,y)
        if r is None or np.isnan(r): skipped.append(a); continue
        vals.append(r)
    print('%-11s median rho=%.4f mean=%.4f n=%d skipped=%d'%(name,np.nanmedian(vals),np.nanmean(vals),len(vals),len(skipped)))
    print('   skipped:',skipped[:6])
