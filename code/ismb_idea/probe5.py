import pandas as pd, numpy as np, os, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
mi=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_indels.csv')
DI=r'D:\protein_datasets\proteingym\extracted\DMS_ProteinGym_indels'
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
wt={r.DMS_id:r.target_seq for r in mi.itertuples()}

def first_diff_pos(wt_s, mut):
    i=0; n=min(len(wt_s),len(mut))
    while i<n and wt_s[i]==mut[i]: i+=1
    return i

rows=[]
for r in mi.itertuples():
    f=os.path.join(DI, r.DMS_id+'.csv')
    if not os.path.exists(f): continue
    d=pd.read_csv(f); s=wt[r.DMS_id]; L=len(s)
    d['dlen']=d.mutated_sequence.str.len()-L
    d['pos']=[first_diff_pos(s,m) for m in d.mutated_sequence]
    # group variants by (pos, dlen sign). within-group multiplicity = edit resolution
    g=d.groupby(['pos','dlen']).size()
    n_per_group=g.values
    # how much variance is between-position vs within-position?
    # use only single-residue
    single=d[d.dlen.abs()==1]
    if len(single)<40: continue
    grp=single.groupby(['pos'])['DMS_score']
    means=grp.mean(); sizes=grp.size()
    grand=single.DMS_score.mean()
    ss_between=float((sizes*(means-grand)**2).sum())
    ss_within=float(((single.DMS_score-single.pos.map(means))**2).sum())
    ss_tot=ss_between+ss_within
    eta2_between = ss_between/ss_tot if ss_tot>0 else np.nan
    rows.append(dict(assay=r.DMS_id, n=len(single), n_pos=single.pos.nunique(),
        max_per_pos=int(sizes.max()), mean_per_pos=round(float(sizes.mean()),2),
        eta2_between=eta2_between, within_var_frac=1-eta2_between))
df=pd.DataFrame(rows).sort_values('within_var_frac')
print('assays with single-residue variants:',len(df))
print()
print('=== variance decomposition: how much fitness variance is BETWEEN positions ===')
print('eta2_between (position explains):  median %.3f  q25 %.3f  q75 %.3f'%(df.eta2_between.median(),df.eta2_between.quantile(.25),df.eta2_between.quantile(.75)))
print('assays where position explains >50%%: %d/%d'%((df.eta2_between>0.5).sum(),len(df)))
print('assays where position explains >80%%: %d/%d'%((df.eta2_between>0.8).sum(),len(df)))
print('assays with mean_per_pos<=1.2 (pure position scan): %d'%(df.mean_per_pos<=1.2).sum())
print()
print(df[['assay','n','n_pos','max_per_pos','mean_per_pos','eta2_between']].head(20).to_string(index=False))
print('...')
print(df[['assay','n','n_pos','max_per_pos','mean_per_pos','eta2_between']].tail(8).to_string(index=False))
df.to_csv('probe_decomp.csv',index=False)
