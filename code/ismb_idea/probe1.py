import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
R=r'D:\arxiv_llm_db\bio_survey_2026'
F=json.load(open(os.path.join(R,'results','E20_feats.json')))
meta=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_indels.csv')
Z=r'D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores'
wt={r.DMS_id:r.target_seq for r in meta.itertuples()}

rows=[]
for a in F:
    p=os.path.join(Z,a+'.csv')
    if not os.path.exists(p): continue
    sc=pd.read_csv(p)
    arr=pd.DataFrame(F[a])
    if len(sc)!=len(arr): continue
    s=wt.get(a)
    if s is None: continue
    L=len(s)
    d=sc.mutated_sequence.str.len()-L
    kind=np.sign(d.values)
    for k,sgn in [('del',-1),('ins',1)]:
        m=kind==sgn
        if m.sum()<40: continue
        y=arr['y'].values[m]
        # position-only baseline: |rel_pos-0.5| and rel_pos
        rp=arr['rel_pos'].values[m]; term=arr['is_terminal'].values[m]
        r_pos = spearmanr(rp,y).correlation
        r_ter = spearmanr(term,y).correlation
        r_pld = spearmanr(arr['plddt_flank'].values[m],y).correlation
        r_bur = spearmanr(arr['burial8'].values[m],y).correlation
        rows.append(dict(assay=a,kind=k,n=int(m.sum()),r_pos=r_pos,r_term=r_ter,r_pld=r_pld,r_bur=r_bur))
df=pd.DataFrame(rows)
print('=== position-only confound check, single-residue indels ===')
print(df.groupby('kind')[['r_pos','r_term','r_pld','r_bur']].agg(['median']).round(3).to_string())
print()
# key: does plddt beat position-only? paired
from scipy.stats import wilcoxon
for k in ['del','ins']:
    t=df[df.kind==k].dropna()
    print(k, 'n=%d  |r_pld|=%.3f vs |r_pos|=%.3f  paired p=%.3g'%(
        len(t), t.r_pld.abs().median(), t.r_pos.abs().median(),
        wilcoxon(t.r_pld.abs(), t.r_pos.abs()).pvalue))
df.to_csv('probe_confound.csv',index=False)
