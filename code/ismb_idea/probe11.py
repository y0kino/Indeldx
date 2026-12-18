import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
MODELS=['Unirep','Wavenet','RITA_s','RITA_m','RITA_l','RITA_xl','Progen2_small','Progen2_medium',
 'Progen2_base','Progen2_large','Progen2_xlarge','ProtGPT2','Tranception_S_no_retrieval',
 'Tranception_M_no_retrieval','Tranception_L_no_retrieval','Tranception_S','Tranception_M',
 'Tranception_L','TranceptEVE_S','TranceptEVE_M','TranceptEVE_L','HMM','Provean','PoET']
# EMPIRICAL signs (measured, not assumed): plddt*, burial*, contact* all NEGATIVE; dcent_mean POSITIVE
SIGN={'plddt_flank':-1,'plddt_mean':-1,'plddt_min':-1,'dcent_mean':+1,
      'burial8':-1,'contact12':-1,'contact10':-1,'contact14':-1,
      'burial6':-1,'burial10':-1,'burial12':-1,'burial14':-1,'bury8':-1,'plddt_frac70':-1}
def R(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<8 or np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
    return spearmanr(a,b).correlation
def z(x):
    x=np.asarray(x,float); s=x.std(); return (x-x.mean())/(s if s>1e-9 else 1)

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
    parts=[]
    for c,sg in SIGN.items():
        if c not in arr: continue
        v=arr[c].values[m].astype(float)
        if np.nanstd(v)<1e-9: continue
        parts.append(sg*pd.Series(v).rank(pct=True).values)
    if not parts: continue
    st=pd.Series(np.nanmean(np.vstack(parts),axis=0)).rank(pct=True).values
    ens_b=pd.Series(ens).groupby(pos).transform('mean').values
    st_b=pd.Series(st).groupby(pos).transform('mean').values
    ens_w=ens-ens_b; st_w=st-st_b
    two  = z(st_b)+0.5*z(ens_w)
    blend= 0.5*z(ens)+0.5*z(st)
    rows.append(dict(assay=a,n=int(m.sum()),rho_ens=R(ens,y),rho_struct=R(st,y),
        rho_blend=R(blend,y),rho_two=R(two,y),
        rho_ensb_stb=R(ens_b,st_b)))
d=pd.DataFrame(rows)
print('n assays',len(d),'variants',d.n.sum())
print()
print('  ensemble (24 models)     median %.4f'%d.rho_ens.median())
print('  structure composite      median %.4f'%d.rho_struct.median())
print('  naive 50/50 blend        median %.4f'%d.rho_blend.median())
print('  TWO-STAGE                median %.4f'%d.rho_two.median())
print()
for nm in ['rho_struct','rho_blend','rho_two']:
    diff=(d[nm]-d.rho_ens).dropna(); w=wilcoxon(diff)
    print('  %-12s - ens: %+.4f  p=%.3g  wins %d/%d'%(nm,diff.median(),w.pvalue,(diff>0).sum(),len(diff)))
d.to_csv('probe_method.csv',index=False)
