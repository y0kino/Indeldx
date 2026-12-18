import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
mi=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_indels.csv')
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
MODELS=['Unirep','Wavenet','RITA_s','RITA_m','RITA_l','RITA_xl','Progen2_small','Progen2_medium',
 'Progen2_base','Progen2_large','Progen2_xlarge','ProtGPT2','Tranception_S_no_retrieval',
 'Tranception_M_no_retrieval','Tranception_L_no_retrieval','Tranception_S','Tranception_M',
 'Tranception_L','TranceptEVE_S','TranceptEVE_M','TranceptEVE_L','HMM','Provean','PoET']
SIGN={'plddt_flank':-1,'plddt_mean':-1,'plddt_min':-1,'dcent_mean':+1,
      'burial8':-1,'contact12':-1,'plddt_frac70':-1}
def R(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<8 or np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
    return spearmanr(a,b).correlation
def z(x):
    x=np.asarray(x,float); s=x.std(); return (x-x.mean())/(s if s>1e-9 else 1)
def rankmean(mats):
    r=[pd.Series(v).rank(pct=True).fillna(0.5).values for v in mats]
    return np.nanmean(np.vstack(r),axis=0)

rows=[]
for a in F:
    p=os.path.join(Z,a+'.csv')
    if not os.path.exists(p): continue
    sc=pd.read_csv(p); arr=pd.DataFrame(F[a])
    if len(sc)!=len(arr): continue
    y=arr['y'].values
    if np.std(y)<1e-9: continue
    # ALL variants (official protocol: per-assay Spearman over entire assay)
    ranks=[]
    for md in MODELS:
        if md not in sc: continue
        v=pd.to_numeric(sc[md],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if v.isna().mean()>0.5 or v.nunique()<5: continue
        ranks.append(v.rank(pct=True).fillna(0.5).values)
    if not ranks: continue
    ens=np.nanmean(np.vstack(ranks),axis=0)
    parts=[]
    for c,sg in SIGN.items():
        if c not in arr: continue
        v=arr[c].values.astype(float)
        if np.nanstd(v)<1e-9: continue
        parts.append(sg*pd.Series(v).rank(pct=True).values)
    if not parts: continue
    st=pd.Series(np.nanmean(np.vstack(parts),axis=0)).rank(pct=True).values
    best_single=max([R(pd.to_numeric(sc[md],errors='coerce').replace([np.inf,-np.inf],np.nan),y) for md in MODELS if md in sc] )
    rows.append(dict(assay=a,n=len(y),
        rho_best_single=best_single,
        rho_poet=R(pd.to_numeric(sc['PoET'],errors='coerce'),y) if 'PoET' in sc else np.nan,
        rho_ens=R(ens,y), rho_struct=R(st,y),
        rho_blend=R(0.5*z(ens)+0.5*z(st),y),
        rho_blend6=R(0.6*z(ens)+0.4*z(st),y),
        rho_blend4=R(0.4*z(ens)+0.6*z(st),y)))
d=pd.DataFrame(rows)
print('=== OFFICIAL PROTOCOL (all variants per assay), n=%d assays ==='%len(d))
print('  PoET (published #1)      median %.4f'%d.rho_poet.median())
print('  best single model        median %.4f'%d.rho_best_single.median())
print('  24-model ensemble        median %.4f'%d.rho_ens.median())
print('  structure alone          median %.4f'%d.rho_struct.median())
print('  blend 0.5/0.5            median %.4f'%d.rho_blend.median())
print('  blend 0.6 ens/0.4 struct median %.4f'%d.rho_blend4.median() if False else '')
print('  blend 0.6/0.4            median %.4f'%d.rho_blend6.median())
print('  blend 0.4/0.6            median %.4f'%d.rho_blend4.median())
print()
for nm in ['rho_ens','rho_blend','rho_blend6','rho_blend4']:
    diff=(d[nm]-d.rho_poet).dropna(); w=wilcoxon(diff)
    print('  %-11s vs PoET: %+.4f p=%.3g wins %d/%d'%(nm,diff.median(),w.pvalue,(diff>0).sum(),len(diff)))
d.to_csv('probe_official.csv',index=False)
print()
print('NOTE: this uses the project structure features on ALL variants incl. multi-residue.')
