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

# THE CRUX: at positions where BOTH a deletion and an insertion were measured,
# can any model tell which of the two edits is worse (beyond the position effect)?
rows=[]
for a in F:
    p=os.path.join(Z,a+'.csv')
    if not os.path.exists(p): continue
    sc=pd.read_csv(p); arr=pd.DataFrame(F[a])
    if len(sc)!=len(arr): continue
    sm=(arr['dlen'].abs()==1).values
    if sm.sum()<60: continue
    pos=arr['pos'].values; dlen=arr['dlen'].values; y=arr['y'].values
    # find positions with both del and ins
    df=pd.DataFrame({'pos':pos,'dlen':dlen,'y':y})[sm]
    piv=df.groupby(['pos','dlen'])['y'].mean().unstack()
    if -1 not in piv or 1 not in piv: continue
    both=piv[[-1,1]].dropna()
    if len(both)<20: continue
    delta_y=(both[1]-both[-1]).values   # ins minus del at same position
    bpos=both.index.values
    # model deltas at same positions
    idx={pp:i for i,pp in enumerate(pos)}
    # build per-position model values: mean over variants of that dlen at that position
    ranks={}
    for md in MODELS:
        if md not in sc: continue
        v=pd.to_numeric(sc[md],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if v.isna().mean()>0.5 or v.nunique()<5: continue
        ranks[md]=v.rank(pct=True).fillna(0.5).values[sm]
    if not ranks: continue
    ens=np.nanmean(np.vstack(list(ranks.values())),axis=0)
    dd=pd.DataFrame({'pos':pos[sm],'dlen':dlen[sm],'ens':ens,'y':y[sm]})
    pv=dd.groupby(['pos','dlen'])[['ens','y']].mean().unstack()
    pv=pv.dropna()
    if len(pv)<20: continue
    dy=(pv[('y',1)]-pv[('y',-1)]).values
    de=(pv[('ens',1)]-pv[('ens',-1)]).values
    rows.append(dict(assay=a,npos=len(pv),rho_ens_delta=R(de,dy),
                     var_delta=float(np.var(dy))))
d=pd.DataFrame(rows)
print('=== THE CRUX: choosing BETWEEN a deletion and an insertion at the same position ===')
print('assays where both del and ins measured at >=20 positions:',len(d))
print('median Spearman(predicted delta, true delta) = %.3f'%d.rho_ens_delta.median())
print('mean   = %.3f ; frac>0.3: %.2f ; frac<0: %.2f'%(d.rho_ens_delta.mean(),(d.rho_ens_delta>0.3).mean(),(d.rho_ens_delta<0).mean()))
print()
print(d.sort_values('rho_ens_delta').to_string(index=False))
