# -*- coding: utf-8 -*-
"""Is the anchor gain from POSITION-DEPENDENT interpolation, or just from having labels?"""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']
rng=np.random.default_rng(11)
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def rk1(v): return pd.Series(np.asarray(v,float)).rank(pct=True).fillna(0.5).values
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def pospart(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
def off(vd): return official({k:v for k,v in vd.items() if v is not None},S['meta'])
POSF={d:np.nanmean(np.vstack([rk1(RZ['PoET'][d]),rk1(ST[d]),rk1(ENS[d])]),axis=0) for d in ids}
BASE={d:zs(ENS[d])+zs(pospart(d,POSF[d])) for d in ids}
print('BASE (zero-shot, no labels) = %.4f'%off({d:rho(BASE[d],Y[d]) for d in ids}))
print()

def run_noise(k,seed=0):
    """k anchors, but their values are put on WRONG positions -> position field destroyed"""
    vd={}
    for d in ids:
        pos=POS[d]; y=Y[d]; ok=np.isfinite(pos)
        up=np.unique(pos[ok])
        if len(up)<k+10: continue
        anch=np.sort(rng.choice(up,k,replace=False))
        av={a:np.nanmean(y[ok][pos[ok]==a]) for a in anch}
        vals=[av[a] for a in sorted(av)]
        sup=np.array(sorted(up)); interp_vals=np.interp(sup,np.array(sorted(av)),np.array(vals))
        fake=dict(zip(sup[rng.permutation(len(up))], interp_vals))
        field=np.array([fake.get(p,np.nan) for p in pos])
        hold=~np.isin(pos[ok],anch)
        m=hold&np.isfinite(field)
        if m.sum()<60: continue
        s=rho(zs(BASE[d][ok][m])+zs(field[m]),y[ok][m])
        if s is not None: vd[d]=s
    return off(vd)

def run_nearest(k,seed=0):
    """use NEAREST anchor value (step function) instead of linear interp -> tests smoothness"""
    vd={}
    for d in ids:
        pos=POS[d]; y=Y[d]; ok=np.isfinite(pos)
        up=np.unique(pos[ok])
        if len(up)<k+10: continue
        anch=np.sort(rng.choice(up,k,replace=False))
        av={a:np.nanmean(y[ok][pos[ok]==a]) for a in anch}
        sa=sorted(av); sv=np.array([av[a] for a in sa])
        nn=sv[np.argmin(np.abs(pos[:,None]-np.array(sa)[None,:]),axis=1)]
        hold=~np.isin(pos[ok],anch)
        m=hold
        if m.sum()<60: continue
        s=rho(zs(BASE[d][ok][m])+zs(nn[ok][m]),y[ok][m])
        if s is not None: vd[d]=s
    return off(vd)

def run_interp(k,mode='even',seed=0):
    vd={}
    for d in ids:
        pos=POS[d]; y=Y[d]; ok=np.isfinite(pos)
        up=np.unique(pos[ok])
        if len(up)<k+10: continue
        if mode=='even':
            idx=np.unique(np.round(np.linspace(0,len(up)-1,k)).astype(int)); anch=up[idx]
        else: anch=np.sort(rng.choice(up,k,replace=False))
        av={a:np.nanmean(y[ok][pos[ok]==a]) for a in anch}
        f=np.interp(pos[ok],sorted(av),[av[a] for a in sorted(av)])
        hold=~np.isin(pos[ok],anch)
        if hold.sum()<60: continue
        s=rho(zs(BASE[d][ok][hold])+zs(f[hold]),y[ok][hold])
        if s is not None: vd[d]=s
    return off(vd),vd

print('%-28s %10s'%('variant','official'))
print('%-28s %10.4f'%('BASE (no labels)',off({d:rho(BASE[d],Y[d]) for d in ids})))
for k in [5,10,20,30]:
    oi,_=run_interp(k,'even')
    on=run_noise(k)
    one=run_nearest(k)
    print('k=%-3d interp(even) %6.4f | nearest %6.4f | WRONG-position %6.4f'%(k,oi,one,on))
print()
print('=== paired: k=20 interp vs PoET (same assays) ===')
o20,vd20=run_interp(20,'even')
vp={d:rho(RZ['PoET'][d],Y[d]) for d in ids}
a=[];b=[]
for d in ids:
    if vd20.get(d) is not None and vp.get(d) is not None: a.append(vd20[d]);b.append(vp[d])
a=np.array(a);b=np.array(b)
print('  n=%d ours %.4f vs PoET %.4f diff %+.4f p=%.3g wins %d/%d'%(
  len(a),np.median(a),np.median(b),np.median(a-b),wilcoxon(a-b).pvalue,(a>b).sum(),len(a)))
