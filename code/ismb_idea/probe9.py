import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr, wilcoxon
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

# THE DECISIVE TEST:
# Can structure predict the DEL-VS-INS choice (delta at same position)?
# This is pure edit-identity signal, position effect is differenced out.
rows=[]
for a in F:
    p=os.path.join(Z,a+'.csv')
    if not os.path.exists(p): continue
    sc=pd.read_csv(p); arr=pd.DataFrame(F[a])
    if len(sc)!=len(arr): continue
    m=(arr['dlen'].abs()==1).values
    if m.sum()<60: continue
    pos=arr['pos'].values[m]; dlen=arr['dlen'].values[m]; y=arr['y'].values[m]
    d=pd.DataFrame({'pos':pos,'dlen':dlen,'y':y})
    piv=d.groupby(['pos','dlen'])['y'].mean().unstack()
    if -1 not in piv or 1 not in piv: continue
    piv=piv[[-1,1]].dropna()
    if len(piv)<20: continue
    bpos=piv.index.values
    dy=(piv[1]-piv[-1]).values
    # structure at those positions (mean over variants)
    st=(-pd.Series(arr['plddt_flank'].values[m]).rank(pct=True).values
        -pd.Series(arr['burial8'].values[m]).rank(pct=True).values
        +pd.Series(arr['contact12'].values[m]).rank(pct=True).values)
    dd=pd.DataFrame({'pos':pos,'st':st})
    stp=dd.groupby('pos')['st'].mean().reindex(bpos).values
    rows.append(dict(assay=a,npos=len(piv),rho_struct_delta=R(stp,dy),
                     rho_struct_delta2=R(-stp,dy)))
r=pd.DataFrame(rows).dropna()
print('=== can STRUCTURE pick delete-vs-insert at the same position? ===')
print('assays:',len(r),' positions total:',r.npos.sum())
print('median rho(struct pred, true del-ins delta) = %.3f'%r.rho_struct_delta.median())
print('best-direction |rho| median = %.3f'%r[['rho_struct_delta','rho_struct_delta2']].abs().max(axis=1).median())
print('frac |rho|>0.3: %.2f'%(r[['rho_struct_delta','rho_struct_delta2']].abs().max(axis=1)>0.3).mean())
print()
print(r.sort_values('rho_struct_delta',ascending=False).head(8).to_string(index=False))
