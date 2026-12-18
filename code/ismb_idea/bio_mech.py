# -*- coding: utf-8 -*-
"""插入缺失耐受的生物学机制：二级结构 + 残基类型 + 局部骨架几何"""
import sys, os, json
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
import numpy as np, pandas as pd
from core import load
PDB = r'D:\protein_datasets\proteingym\extracted_structures\ProteinGym_AF2_structures'
S = load(); Y=S['Y']; POS=S['POS']; DLEN=S['DLEN']; meta=S['meta']
TDL = {d: -DLEN[d] for d in S['ids']}
T2O = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
       'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
       'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

def read_ca(pdb):
    ca={}; seq={}
    for line in open(pdb):
        if not line.startswith('ATOM'): continue
        if line[12:16].strip()!='CA': continue
        r=int(line[22:26])
        ca[r]=np.array([float(line[30:38]),float(line[38:46]),float(line[46:54])])
        seq[r]=T2O.get(line[17:20].strip(),'X')
    return ca,seq

def ss_of(ca):
    """P-SEA 式近似：CA 虚拟二面角"""
    ks=sorted(ca); ss={}
    for i in range(len(ks)):
        if i<1 or i>len(ks)-3: ss[ks[i]]='C'; continue
        a,b,c,d=ca[ks[i-1]],ca[ks[i]],ca[ks[i+1]],ca[ks[i+2]]
        b1=b-a; b2=c-b; b3=d-c
        n1=np.cross(b1,b2); n2=np.cross(b2,b3)
        if np.linalg.norm(n1)<1e-6 or np.linalg.norm(n2)<1e-6: ss[ks[i]]='C'; continue
        ang=np.degrees(np.arctan2(np.dot(np.cross(n1,n2),b2/np.linalg.norm(b2)),
                                  np.dot(n1,n2)))
        ss[ks[i]] = 'H' if 30<ang<110 else ('E' if abs(ang)>130 else 'C')
    return ss

# 逐位点记录
recs=[]
for d in S['ids']:
    up=meta[d]['UniProt_ID']; pdb=os.path.join(PDB,up+'.pdb')
    if not os.path.exists(pdb): continue
    ca,seq=read_ca(pdb)
    if len(ca)<10: continue
    ss=ss_of(ca)
    base=min(ca)
    ok=np.isfinite(POS[d])&np.isfinite(Y[d])
    if ok.sum()<50: continue
    df=pd.DataFrame({'p':POS[d][ok].astype(int),'y':Y[d][ok]})
    g=df.groupby('p')['y'].mean()
    for p,ym in g.items():
        rn=base+p
        if rn not in ca: continue
        # 局部几何
        prev=ca.get(rn-1); nxt=ca.get(rn+1)
        span=np.linalg.norm(prev-nxt) if (prev is not None and nxt is not None) else np.nan
        recs.append(dict(assay=d,pos=p,y=ym,ss=ss.get(rn,'C'),
                         aa=seq.get(rn,'X'),
                         span=span,
                         is_term=1 if (p<5 or p>len(seq)-6) else 0))
R=pd.DataFrame(recs)
print('位点记录数:',len(R),' 套数:',R.assay.nunique())
print()
print('=== 二级结构分布 ===')
print(R.ss.value_counts(normalize=True).round(3).to_string())
print()
# 套内标准化后的耐受度，避免跨套尺度差
R['z']=R.groupby('assay')['y'].transform(lambda x:(x-x.mean())/(x.std()+1e-9))
print('=== 每类二级结构的平均耐受度（套内 z 分数）===')
print(R.groupby('ss')['z'].agg(['mean','count']).round(3).to_string())
print()
print('=== 残基类型的平均耐受度（套内 z 分数）===')
t=R.groupby('aa')['z'].agg(['mean','count']).sort_values('mean')
print(t.round(3).to_string())
R.to_csv('bio_sites.csv',index=False)
