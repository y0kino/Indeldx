import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
def R(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<8 or np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
    return spearmanr(a,b).correlation

# 1) ROW ALIGNMENT CHECK: does E20 'y' match the score file DMS_score in the same order?
print('=== 1. row-alignment check (E20 y vs score-file DMS_score) ===')
bad=0; good=0; worst=[]
for a in F:
    p=os.path.join(Z,a+'.csv')
    if not os.path.exists(p): continue
    sc=pd.read_csv(p); ys=np.array([r['y'] for r in F[a]])
    if len(sc)!=len(ys): continue
    r=R(sc.DMS_score.values,ys)
    if r is not None and r>0.999: good+=1
    else: bad+=1; worst.append((a,round(r,3) if r is not None else None))
print('assays with y == DMS_score (rho>0.999):',good,' mismatched:',bad)
for w in worst[:8]: print('   MISMATCH',w)

# 2) reproduce the documented 0.411 with the ORIGINAL 5 features
print()
print('=== 2. structure-only, official protocol, sign conventions ===')
FIVE=['plddt_flank','plddt_mean','dcent_mean','burial8','contact12']
SIGN_DOC={'plddt_flank':+1,'plddt_mean':+1,'dcent_mean':+1,'burial8':+1,'contact12':+1}  # as in prior work (raw, no sign flip)
SIGN_EMP={'plddt_flank':-1,'plddt_mean':-1,'dcent_mean':+1,'burial8':-1,'contact12':-1} # measured
def comp(arr,m,SIGN):
    parts=[]
    for c in FIVE:
        v=arr[c].values[m].astype(float)
        if np.nanstd(v)<1e-9: continue
        parts.append(SIGN[c]*pd.Series(v).rank(pct=True).values)
    if not parts: return None
    return pd.Series(np.nanmean(np.vstack(parts),axis=0)).rank(pct=True).values
for name,SIGN in [('as-documented(+all)',SIGN_DOC),('measured signs',SIGN_EMP)]:
    vals=[]
    for a in F:
        p=os.path.join(Z,a+'.csv')
        if not os.path.exists(p): continue
        arr=pd.DataFrame(F[a]); m=np.ones(len(arr),bool)
        st=comp(arr,m,SIGN)
        if st is None: continue
        r=R(st,arr.y.values)
        if r is not None: vals.append(r)
    print('  %-20s median rho = %.4f  (n=%d)'%(name,np.median(vals),len(vals)))
