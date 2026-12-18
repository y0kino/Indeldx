import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
MODELS=['Unirep','Wavenet','RITA_s','RITA_m','RITA_l','RITA_xl','Progen2_small','Progen2_medium',
 'Progen2_base','Progen2_large','Progen2_xlarge','ProtGPT2','Tranception_S_no_retrieval',
 'Tranception_M_no_retrieval','Tranception_L_no_retrieval','Tranception_S','Tranception_M',
 'Tranception_L','TranceptEVE_S','TranceptEVE_M','TranceptEVE_L','HMM','Provean','PoET']
def R(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<8 or np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
    return spearmanr(a,b).correlation

rows=[]
for a in F:
    p=os.path.join(Z,a+'.csv')
    if not os.path.exists(p): continue
    sc=pd.read_csv(p); arr=pd.DataFrame(F[a])
    if len(sc)!=len(arr): continue
    m=(arr['dlen'].abs()==1).values
    if m.sum()<60: continue
    pos=arr['pos'].values[m]; y=arr['y'].values[m]
    if len(np.unique(pos))<15: continue
    ranks=[]
    for md in MODELS:
        if md not in sc: continue
        v=pd.to_numeric(sc[md],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if v.isna().mean()>0.5 or v.nunique()<5: continue
        ranks.append(v.rank(pct=True).fillna(0.5).values[m])
    if not ranks: continue
    ens=np.nanmean(np.vstack(ranks),axis=0)
    # ORACLE position: per-position mean of truth (leave-one-out to avoid self-inflation)
    s=pd.Series(y)
    g=s.groupby(pos)
    cnt=g.transform('count'); msum=g.transform('sum')
    loo=safe=np.where(cnt>1,(msum-s)/np.maximum(cnt-1,1),np.nan)
    # oracle full (with self) = upper bound; LOO = honest
    full=g.transform('mean').values
    rows.append(dict(assay=a,n=int(m.sum()),npos=g.ngroups,
        rho_ens=R(ens,y), rho_oracle_pos_full=R(full,y), rho_oracle_pos_loo=R(loo,y),
        rho_truth_self=R(y,y)))
d=pd.DataFrame(rows)
print('n assays',len(d),' total variants',d.n.sum())
print()
print('=== DECOMPOSITION CEILING (single-residue indels) ===')
print('  ensemble (24 models):        median rho = %.3f'%d.rho_ens.median())
print('  ORACLE position (LOO):       median rho = %.3f   <- what "know the position effect" buys'%d.rho_oracle_pos_loo.median())
print('  ORACLE position (self-incl): median rho = %.3f   <- absolute upper bound for position-only model'%d.rho_oracle_pos_full.median())
print()
print('  => headroom available to an EDIT-AWARE model (oracle_pos_loo -> 1.0): %.3f'%(1-d.rho_oracle_pos_loo.median()))
print('  => of which the current ensemble captures: %.3f'%(d.rho_ens.median()))
print()
print('frac of assays where model is BELOW oracle-position:',(d.rho_ens<d.rho_oracle_pos_loo).mean().round(3))
d.to_csv('probe_ceiling.csv',index=False)
print()
print(d[['assay','n','npos','rho_ens','rho_oracle_pos_loo']].sort_values('rho_ens').head(10).to_string(index=False))
