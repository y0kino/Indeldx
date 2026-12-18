import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
meta=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_indels.csv')
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
wt={r.DMS_id:r.target_seq for r in meta.itertuples()}
MODELS=['Unirep','Wavenet','RITA_s','RITA_m','RITA_l','RITA_xl','Progen2_small','Progen2_medium',
 'Progen2_base','Progen2_large','Progen2_xlarge','ProtGPT2','Tranception_S_no_retrieval',
 'Tranception_M_no_retrieval','Tranception_L_no_retrieval','Tranception_S','Tranception_M',
 'Tranception_L','TranceptEVE_S','TranceptEVE_M','TranceptEVE_L','HMM','Provean','PoET']

rows=[]
for a in F:
    p=os.path.join(Z,a+'.csv')
    if not os.path.exists(p): continue
    sc=pd.read_csv(p); arr=pd.DataFrame(F[a])
    if len(sc)!=len(arr): continue
    s=wt.get(a); L=len(s); d=sc.mutated_sequence.str.len()-L
    y=arr['y'].values
    if np.nanstd(y)<1e-9: continue
    ranks=[]
    for m in MODELS:
        if m not in sc: continue
        v=pd.to_numeric(sc[m],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if v.isna().mean()>0.5 or v.nunique()<5: continue
        ranks.append(v.rank(pct=True).fillna(0.5).values)
    if not ranks: continue
    base=np.nanmean(np.vstack(ranks),axis=0)
    sfeats=['plddt_flank','plddt_mean','dcent_mean','burial8','contact12']
    srank=[]
    for f in sfeats:
        v=arr[f].values.astype(float)
        if np.nanstd(v)<1e-9: continue
        srank.append(pd.Series(v).rank(pct=True).fillna(0.5).values)
    if not srank: continue
    st=np.nanmean(np.vstack(srank),axis=0)
    comb=(base+st)/2
    kind='del' if (d<0).sum()>(d>0).sum() else ('ins' if (d>0).any() else 'mixed')
    single = d.abs().max()<=1
    rows.append(dict(assay=a,n=len(y),single=single,
        rho_base=spearmanr(base,y).correlation,
        rho_struct=spearmanr(st,y).correlation,
        rho_comb=spearmanr(comb,y).correlation))
df=pd.DataFrame(rows)
print('assays',len(df))
print('median rho  base=%.4f  struct=%.4f  comb=%.4f'%(df.rho_base.median(),df.rho_struct.median(),df.rho_comb.median()))
w=wilcoxon(df.rho_comb,df.rho_base)
print('ALL: comb-base median diff=%.4f p=%.3g wins %d/%d'%((df.rho_comb-df.rho_base).median(),w.pvalue,(df.rho_comb>df.rho_base).sum(),len(df)))
sub=df[df.single]
w2=wilcoxon(sub.rho_comb,sub.rho_base)
print('SINGLE-RESIDUE (n=%d): base=%.4f struct=%.4f comb=%.4f  diff=%.4f p=%.3g wins %d/%d'%(
    len(sub),sub.rho_base.median(),sub.rho_struct.median(),sub.rho_comb.median(),
    (sub.rho_comb-sub.rho_base).median(),w2.pvalue,(sub.rho_comb>sub.rho_base).sum(),len(sub)))
df.to_csv('probe_ensemble.csv',index=False)
