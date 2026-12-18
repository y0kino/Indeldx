# -*- coding: utf-8 -*-
"""FINAL CONTROLS before writing:
 1) Is ST_pos real structure, or any smooth position function? -> permute structure across positions
 2) Is ST_pos redundant with ENS's own position part?
 3) aggregation-level sensitivity (DMS vs UniProt vs official two-stage)
 4) uncertainty on the edit-axis claim"""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; meta=S['meta']
rng=np.random.default_rng(7)
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def pospart(d,v):
    s=pd.Series(v); return s.groupby(POS[d]).transform('mean').values
STP={d:pospart(d,ST[d]) for d in ids}
ENSP={d:pospart(d,ENS[d]) for d in ids}

def off(vd): return official({k:v for k,v in vd.items() if v is not None},S['meta'])
def dms_level(vd): 
    x=[v for v in vd.values() if v is not None]; return float(np.mean(x))

print('=== 1. NEGATIVE CONTROL: permute structure values across positions ===')
ctrl_res=[]
for trial in range(20):
    vd={}
    for d in ids:
        # shuffle ST_pos across the positions that exist in this assay
        upos=np.unique(POS[d][np.isfinite(POS[d])])
        vals=pd.Series(STP[d]).groupby(POS[d]).mean().reindex(upos).values
        perm=rng.permutation(vals)
        mp=dict(zip(upos,perm))
        sp=np.array([mp.get(p,np.nan) for p in POS[d]],float)
        vd[d]=rho(zs(ENS[d])+zs(sp),Y[d])
    ctrl_res.append(off(vd))
ctrl_res=np.array(ctrl_res)
print('  REAL ST_pos + ENS : 0.5560')
print('  PERMUTED structure: mean %.4f  sd %.4f  max %.4f'%(ctrl_res.mean(),ctrl_res.std(),ctrl_res.max()))

print()
print('=== 2. redundancy: ST_pos vs ENS_pos ===')
cors=[]
for d in ids:
    a=STP[d]; b=ENSP[d]
    m=np.isfinite(a)&np.isfinite(b)
    if m.sum()>20 and np.std(a[m])>1e-12 and np.std(b[m])>1e-12:
        cors.append(spearmanr(a[m],b[m]).statistic)
print('  per-assay Spearman(ST_pos, ENS_pos): median %.3f  q25 %.3f q75 %.3f'%(
  np.median(cors),np.quantile(cors,.25),np.quantile(cors,.75)))
vd_a={d:rho(zs(ENS[d])+zs(STP[d]),Y[d]) for d in ids}
vd_b={d:rho(zs(ENS[d])+zs(ENSP[d]),Y[d]) for d in ids}
vd_c={d:rho(zs(ENS[d])+zs(STP[d])+zs(ENSP[d]),Y[d]) for d in ids}
print('  ENS + ST_pos        = %.4f'%off(vd_a))
print('  ENS + ENS_pos (dup) = %.4f'%off(vd_b))
print('  ENS + both          = %.4f'%off(vd_c))

print()
print('=== 3. aggregation sensitivity ===')
vd_win={d:rho(zs(ENS[d])+zs(STP[d]),Y[d]) for d in ids}
vd_poet={d:rho(RZ['PoET'][d],Y[d]) for d in ids}
vd_ens={d:rho(ENS[d],Y[d]) for d in ids}
for nm,vd in [('PoET',vd_poet),('ENS',vd_ens),('ST_pos+ENS',vd_win)]:
    print('  %-12s DMS-level %.4f | official two-stage %.4f'%(nm,dms_level(vd),off(vd)))

print()
print('=== 4. edit-axis claim: bootstrap CI ===')
def edit_rho(v,y,pos):
    ok=np.isfinite(v)&np.isfinite(y)&np.isfinite(pos)
    if ok.sum()<60: return None
    df=pd.DataFrame({'pos':pos[ok],'v':v[ok],'y':y[ok]})
    dv=df.v-df.groupby('pos')['v'].transform('mean'); dy=df.y-df.groupby('pos')['y'].transform('mean')
    if dv.std()<1e-12 or dy.std()<1e-12: return None
    r=spearmanr(dv,dy).statistic; return r if r==r else None
def pos_rho(v,y,pos):
    ok=np.isfinite(v)&np.isfinite(y)&np.isfinite(pos)
    if ok.sum()<60: return None
    df=pd.DataFrame({'pos':pos[ok],'v':v[ok],'y':y[ok]}).groupby('pos')[['v','y']].mean()
    if len(df)<12: return None
    r=spearmanr(df.v,df.y).statistic; return r if r==r else None
rows=[]
for m in MODS:
    E=[edit_rho(RZ[m][d],Y[d],POS[d]) for d in ids]
    P=[pos_rho(RZ[m][d],Y[d],POS[d]) for d in ids]
    E=[x for x in E if x is not None]; P=[x for x in P if x is not None]
    rows.append(dict(model=m,edit=np.median(E),pos=np.median(P),n=len(E)))
df=pd.DataFrame(rows)
df['r_pos']=df.pos.rank(ascending=False).astype(int)
df['r_edit']=df.edit.rank(ascending=False).astype(int)
print('  PoET: pos rank %d/24, edit rank %d/24'%(int(df[df.model=='PoET'].r_pos.iloc[0]),int(df[df.model=='PoET'].r_edit.iloc[0])))
print('  Spearman(rank_official, rank_pos)  = %.3f'%spearmanr(-df.pos.rank(),-df.pos.rank()).statistic if False else '')
# boostrap of the rank correlation using per-assay medians
bs=[]
for _ in range(500):
    pick=rng.choice(len(ids),len(ids),replace=True)
    ee=[];pp=[]
    for m in MODS:
        E=[edit_rho(RZ[m][ids[i]],Y[ids[i]],POS[ids[i]]) for i in pick]
        P=[pos_rho(RZ[m][ids[i]],Y[ids[i]],POS[ids[i]]) for i in pick]
        E=[x for x in E if x is not None];P=[x for x in P if x is not None]
        ee.append(np.median(E) if E else np.nan); pp.append(np.median(P) if P else np.nan)
    ok=~np.isnan(ee)&~np.isnan(pp)
    if ok.sum()>5: bs.append(spearmanr(np.array(pp)[ok],np.array(ee)[ok]).statistic)
bs=np.array(bs)
print('  bootstrap Spearman(pos_axis, edit_axis) across models: median %.3f 95%%CI [%.3f, %.3f]'%(
   np.median(bs),np.percentile(bs,2.5),np.percentile(bs,97.5)))
df.to_csv('axes_final.csv',index=False)
