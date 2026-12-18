import pandas as pd, numpy as np, os, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
mi=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_indels.csv')
ms=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_substitutions.csv')
DI=r'D:\protein_datasets\proteingym\extracted\DMS_ProteinGym_indels'
DS=r'D:\protein_datasets\proteingym\extracted\DMS_ProteinGym_substitutions'

def parse_single_indel(wt, mut):
    L=len(wt)
    if len(mut)==L-1:
        i=0
        while i<len(mut) and wt[i]==mut[i]: i+=1
        if wt[i+1:]==mut[i:]: return ('del', i)
    elif len(mut)==L+1:
        i=0
        while i<L and wt[i]==mut[i]: i+=1
        if wt[i:]==mut[i+1:]: return ('ins', i)
    return (None,None)

def parse_sub(wt, mut):
    if len(mut)!=len(wt): return None
    dif=[i for i in range(len(wt)) if wt[i]!=mut[i]]
    if len(dif)!=1: return None
    return dif[0]

# paired proteins, same assay system
mi_t=mi[mi.selection_type.astype(str).str.contains('cDNA',na=False)]
ms_t=ms[ms.selection_type.astype(str).str.contains('cDNA',na=False)]
paired=sorted(set(mi_t.UniProt_ID)&set(ms_t.UniProt_ID))
print('paired proteins',len(paired))

recs=[]
for prot in paired:
    ri=mi_t[mi_t.UniProt_ID==prot].iloc[0]
    rs=ms_t[ms_t.UniProt_ID==prot].iloc[0]
    fip=os.path.join(DI, ri.DMS_id+'.csv'); fsp=os.path.join(DS, rs.DMS_id+'.csv')
    if not (os.path.exists(fip) and os.path.exists(fsp)): continue
    di=pd.read_csv(fip); ds=pd.read_csv(fsp)
    wt=ri.target_seq
    # indel effect per position (deletion, single residue)
    ie={}
    for m,y in zip(di.mutated_sequence, di.DMS_score):
        k,p=parse_single_indel(wt,m)
        if k=='del' and p is not None: ie.setdefault(p,[]).append(y)
    ie={p:np.mean(v) for p,v in ie.items()}
    # substitution effect per position (mean over substitutions at that position)
    se={}
    for m,y in zip(ds.mutated_sequence, ds.DMS_score):
        p=parse_sub(wt,m)
        if p is not None: se.setdefault(p,[]).append(y)
    se={p:np.mean(v) for p,v in se.items()}
    common=sorted(set(ie)&set(se))
    if len(common)<20: continue
    a=np.array([ie[p] for p in common]); b=np.array([se[p] for p in common])
    if np.std(a)<1e-9 or np.std(b)<1e-9: continue
    r=spearmanr(a,b).correlation
    recs.append(dict(protein=prot,n_indel_pos=len(ie),n_sub_pos=len(se),n_common=len(common),rho=r))
df=pd.DataFrame(recs)
print('usable paired proteins:',len(df))
print('total common positions:', df.n_common.sum())
print()
print('=== at the SAME position: deletion effect vs substitution effect ===')
print('median Spearman = %.3f ; mean = %.3f'%(df.rho.median(), df.rho.mean()))
print('quartiles:', np.round(df.rho.quantile([.25,.5,.75]).values,3))
print('frac positive:', (df.rho>0).mean().round(3))
print()
print(df.sort_values('rho').to_string(index=False))
df.to_csv('probe_paired_orthogonality.csv',index=False)
