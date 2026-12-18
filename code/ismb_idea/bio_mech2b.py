# -*- coding: utf-8 -*-
import sys, os, json
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
import numpy as np, pandas as pd
import core
S = core.load(); Y=S['Y']; POS=S['POS']; DLEN=S['DLEN']
TDL={d:-DLEN[d] for d in S['ids']}
R = pd.read_csv('bio_sites.csv')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))

print('=== 一、二级结构效应与 pLDDT 的关系 ===')
rows=[]
for d in R.assay.unique():
    if d not in F or d not in Y: continue
    arr=pd.DataFrame(F[d])
    if len(arr)!=len(Y[d]): continue
    pos=POS[d]; ok=np.isfinite(pos)
    if ok.sum()<50: continue
    df=pd.DataFrame({'p':pos[ok].astype(int),'y':Y[d][ok],'plddt':arr['plddt_mean'].values[ok]})
    g=df.groupby('p')[['y','plddt']].mean().reset_index()
    g['assay']=d
    rows.append(g)
P=pd.concat(rows,ignore_index=True)
P['z']=P.groupby('assay')['y'].transform(lambda x:(x-x.mean())/(x.std()+1e-9))
P['pz']=P.groupby('assay')['plddt'].transform(lambda x:(x-x.mean())/(x.std()+1e-9))
P['pbin']=P.groupby('assay')['pz'].transform(lambda x: pd.qcut(x.rank(method='first'),3,labels=['low','mid','high']))
R2=R.rename(columns={'pos':'p'})
M=P.merge(R2[['assay','p','ss','aa']],on=['assay','p'],how='inner')
print('  合并位点:',len(M))
print()
print('  各二级结构的 pLDDT 中位:')
print(M.groupby('ss')['plddt'].median().round(1).to_string())
print()
print('  分 pLDDT 层后各类二级结构的耐受度（套内 z）:')
tab=M.groupby(['pbin','ss'],observed=True)['z'].mean().unstack()
print(tab.round(3).to_string())
print()
print('=== 二、编辑大小 vs 位点解释力 ===')
res=[]
for d in R.assay.unique():
    if d not in Y: continue
    sub=R[R.assay==d]
    if len(sub)<40: continue
    dl=np.abs(TDL[d]); ok=np.isfinite(dl)
    if ok.sum()<40: continue
    sst=((sub.z-sub.z.mean())**2).sum()
    if sst<=0: continue
    pm=sub.groupby('pos')['z'].transform('mean')
    res.append(dict(assay=d, med_edit=float(np.median(dl[ok])),
                    eta2=float(((pm-sub.z.mean())**2).sum()/sst)))
E=pd.DataFrame(res)
E['bin']=pd.cut(E.med_edit,[0,1.01,3.01,100],labels=['单残基','2-3','>3'])
print(E.groupby('bin',observed=True).agg(n=('assay','size'),eta2=('eta2','median')).round(3).to_string())
