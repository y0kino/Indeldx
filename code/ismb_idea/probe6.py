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
def R(v1,v2):
    v1=np.asarray(v1,float); v2=np.asarray(v2,float)
    if len(v1)<10 or np.std(v1)<1e-9 or np.std(v2)<1e-9: return np.nan
    return spearmanr(v1,v2).correlation

rows=[]
for a in F:
    p=os.path.join(Z,a+'.csv')
    if not os.path.exists(p): continue
    sc=pd.read_csv(p); arr=pd.DataFrame(F[a])
    if len(sc)!=len(arr): continue
    m=(arr['dlen'].abs()==1).values          # SINGLE mask
    if m.sum()<60: continue
    pos=arr['pos'].values[m]; y=arr['y'].values[m]
    df=pd.DataFrame({'pos':pos,'y':y})
    if df.pos.nunique()<15: continue
    posmean=df.groupby('pos')['y'].transform('mean').values
    yb=posmean; yw=y-posmean
    if np.std(yw)<0.15*np.std(y): continue
    st=(-pd.Series(arr['plddt_flank'].values[m]).rank(pct=True)
        -pd.Series(arr['plddt_mean'].values[m]).rank(pct=True)
        +pd.Series(arr['dcent_mean'].values[m]).rank(pct=True)
        +pd.Series(arr['burial8'].values[m]).rank(pct=True)
        +pd.Series(arr['contact12'].values[m]).rank(pct=True)).values
    st=pd.Series(st).rank(pct=True).values
    ranks=[]
    for md in MODELS:
        if md not in sc: continue
        v=pd.to_numeric(sc[md],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if v.isna().mean()>0.5 or v.nunique()<5: continue
        ranks.append(v.rank(pct=True).fillna(0.5).values[m])
    if not ranks: continue
    ens=np.nanmean(np.vstack(ranks),axis=0)
    posser=pd.Series(pos)
    st_s=posser.groupby(pos).transform('mean').values
    ens_s=posser.groupby(pos).transform('mean').values
    # within: subtract per-position mean from predictor too
    st_w=st-st_s; ens_w=ens-ens_s
    rows.append(dict(assay=a,n=int(m.sum()),npos=int(df.pos.nunique()),
        struct_between=R(st_s,yb), ens_between=R(ens_s,yb),
        struct_within=R(st_w,yw), ens_within=R(ens_w,yw),
        struct_all=R(st,y), ens_all=R(ens,y)))
d=pd.DataFrame(rows)
print('assays with real within-position variation:',len(d))
print()
print(d[['struct_between','ens_between','struct_within','ens_within','struct_all','ens_all']].agg(['median','mean']).round(3).to_string())
print()
print('frac assay where structure BEATS ensemble:')
print('  between-position:', (d.struct_between>d.ens_between).mean().round(3))
print('  within-position :', (d.struct_within>d.ens_within).mean().round(3))
d.to_csv('probe_decomp2.csv',index=False)
