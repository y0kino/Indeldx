# -*- coding: utf-8 -*-
"""编辑大小如何调节"位点决定耐受"这条规律"""
import sys
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
import numpy as np, pandas as pd
import core
from scipy.stats import spearmanr
S=core.load(); Y=S['Y']; POS=S['POS']; DLEN=S['DLEN']
TDL={d:-DLEN[d] for d in S['ids']}
rows=[]
for d in S['ids']:
    y=Y[d]; pos=POS[d]; dl=np.abs(TDL[d])
    ok=np.isfinite(pos)&np.isfinite(y)
    if ok.sum()<60: continue
    df=pd.DataFrame({'p':pos[ok],'y':y[ok],'dl':dl[ok]})
    # 只用单残基变异内部比较，避免长度直接混进
    if df.p.nunique()<10: continue
    sst=((df.y-df.y.mean())**2).sum()
    if sst<=0: continue
    pm=df.groupby('p')['y'].transform('mean')
    rows.append(dict(assay=d, eta2=float(((pm-df.y.mean())**2).sum()/sst),
                     med_edit=float(np.median(df.dl)), n=int(ok.sum()),
                     max_edit=float(df.dl.max())))
E=pd.DataFrame(rows)
E['bin']=pd.cut(E.med_edit,[0,1.01,3.01,1e9],labels=['单残基','2-3','>3'])
print('=== 按中位编辑大小分组 ===')
print(E.groupby('bin',observed=True).agg(n套=('assay','size'),位点解释力中位=('eta2','median'),
     变异数=('n','sum')).round(3).to_string())
print()
print('=== 全部套上的秩相关 ===')
r,pv=spearmanr(E.med_edit,E.eta2)
print('  med_edit vs eta2: rho=%+.3f p=%.3g'%(r,pv))
print()
print('  注：正值来自 44 套单残基数据（eta2 高且编辑大小恒为 1）的聚集，')
print('  分组看才是清晰下行。n>3 的套只有 1 个，不可据此下结论。')
print()
print('=== 大编辑的套明细 ===')
print(E[E.med_edit>2][['assay','med_edit','eta2','n']].to_string(index=False,float_format=lambda x:'%.3f'%x))
