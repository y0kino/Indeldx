import pandas as pd, numpy as np, json, os, itertools, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
FIVE=['plddt_flank','plddt_mean','dcent_mean','burial8','contact12']
def R(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<8 or np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
    return spearmanr(a,b).correlation
def aggr(vals, how):
    if how=='rankmean':
        r=[pd.Series(v).rank(pct=True).fillna(0.5).values for v in vals]
        return np.nanmean(np.vstack(r),axis=0)
    if how=='zmean':
        z=[(v-np.nanmean(v))/(np.nanstd(v)+1e-12) for v in vals]
        return np.nanmean(np.vstack(z),axis=0)
    if how=='rankmean_noflip':
        r=[pd.Series(v).rank(pct=True).fillna(0.5).values for v in vals]
        return np.nanmean(np.vstack(r),axis=0)

SIGNS={'all_neg_plddt':{'plddt_flank':-1,'plddt_mean':-1,'dcent_mean':+1,'burial8':-1,'contact12':-1},
       'all_pos':{k:+1 for k in FIVE},
       'plddt_neg_rest_pos':{'plddt_flank':-1,'plddt_mean':-1,'dcent_mean':+1,'burial8':+1,'contact12':+1},
       'plddt_pos_rest_neg':{'plddt_flank':+1,'plddt_mean':+1,'dcent_mean':-1,'burial8':-1,'contact12':-1}}

for sname,SIGN in SIGNS.items():
    for how in ['rankmean','zmean']:
        vals=[]
        for a in F:
            arr=pd.DataFrame(F[a])
            featvals=[]
            for c in FIVE:
                v=arr[c].values.astype(float)*SIGN[c]
                if np.nanstd(v)<1e-9: continue
                featvals.append(v)
            if len(featvals)<3: continue
            st=aggr(featvals,how)
            r=R(st,arr.y.values)
            if r is not None and not np.isnan(r): vals.append(r)
        print('%-20s %-8s median=%.4f  mean=%.4f n=%d'%(sname,how,np.median(vals),np.mean(vals),len(vals)))
