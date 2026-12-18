# -*- coding: utf-8 -*-
"""检验：二级结构效应是否独立于 pLDDT；编辑大小如何调节"""
import sys, os, json
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
R = pd.read_csv('bio_sites.csv')
S=None
import core
S=core.load(); Y=S['Y']; DLEN=S['DLEN']
TDL={d:-DLEN[d] for d in S['ids']}

print('=== 一、二级结构效应是否被 pLDDT 混淆 ===')
# 把已算好的结构特征接进来
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
rows=[]
for d in R.assay.unique():
    if d not in F: continue
    arr=pd.DataFrame(F[d])
    if len(arr)!=len(Y[d]): continue
    pos=core.load()['POS'][d]
    ok=np.isfinite(pos)
    if ok.sum()<50: continue
    df=pd.DataFrame({'p':pos[ok].astype(int),'y':Y[d][ok],'plddt':arr['plddt_mean'].values[ok]})
    g=df.groupby('p')[['y','plddt']].mean()
    for p,row in g.iterrows():
        rows.append(dict(assay=d,pos=p,y=row.y,plddt=row.plddt))
P=pd.DataFrame(rows)
P['z']=P.groupby('assay')['y'].transform(lambda x:(x-x.mean())/(x.std()+1e-9))
P['pz']=P.groupby('assay')['plddt'].transform(lambda x:(x-x.mean())/(x.std()+1e-9))
M=P.merge(R[['assay','pos','ss','aa']],on=['assay','pos'],how='inner')
print('合并位点:',len(M))
print()
print('  各二级结构内的 pLDDT 中位:')
print(M.groupby('ss')['plddt'].median().round(1).to_string())
print()
print('  控制 pLDDT 后（在 pLDDT 三分位分层内）二级结构的耐受度:')
M['pbin']=M.groupby('assay')['pz'].transform(lambda x:pd.qcut(x,3,labels=['low','mid','high'],duplicates='drop'))
tab=M.groupby(['pbin','ss'],observed=True)['z'].mean().unstack()
print(tab.round(3).to_string())
print()
print('=== 二、编辑大小如何影响位点效应的强度 ===')
res=[]
for d in R.assay.unique():
    if d not in Y: continue
    y=R[R.assay==d]
    if len(y)<40: continue
    dl=np.abs(TDL[d]); ok=np.isfinite(dl)
    if ok.sum()<40: continue
    med=np.median(dl[ok])
    # 组内方差占比
    df=pd.DataFrame({'p':R[R.assay==d]['pos'].values,'z':R[R.assay==d]['z'].values})
    if len(df)<40: continue
    sst=((df.z-df.z.mean())**2).sum()
    pm=df.groupby('p')['z'].transform('mean')
    eta=((pm-df.z.mean())**2).sum()/sst if sst>0 else np.nan
    res.append(dict(assay=d,med_edit=med,eta2=eta))
E=pd.DataFrame(res).dropna()
E['bin']=pd.cut(E.med_edit,[0,1,3,100],labels=['1','2-3','>3'])
print(E.groupby('bin',observed=True).agg(n=('assay','size'),eta2=('eta2','median')).round(3).to_string())
