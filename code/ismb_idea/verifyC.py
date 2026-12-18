# -*- coding: utf-8 -*-
"""Verify candidate C (transductive position completion) with FAIR baselines."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
TDL={d:-DLEN[d] for d in ids}
rng=np.random.default_rng(11)
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def rk1(v):
    return pd.Series(np.asarray(v,float)).rank(pct=True).fillna(0.5).values
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def pospart(d,v):
    return pd.Series(v).groupby(POS[d]).transform('mean').values
def off(vd): return official({k:v for k,v in vd.items() if v is not None},S['meta'])

# ---- zero-shot position field (no labels) ----
POSF={}
for d in ids:
    a=rk1(RZ['PoET'][d]); b=rk1(ST[d]); c=rk1(ENS[d])
    POSF[d]=np.nanmean(np.vstack([a,b,c]),axis=0)
POSFb={d:pospart(d,POSF[d]) for d in ids}

print('=== C0: zero-shot position field alone / with ENS ===')
print('  PoET                     = %.4f'%off({d:rho(RZ["PoET"][d],Y[d]) for d in ids}))
print('  ENS                      = %.4f'%off({d:rho(ENS[d],Y[d]) for d in ids}))
print('  ENS + ST_pos             = %.4f'%off({d:rho(zs(ENS[d])+zs(pospart(d,ST[d])),Y[d]) for d in ids}))
print('  ENS + POSF_pos           = %.4f'%off({d:rho(zs(ENS[d])+zs(POSFb[d]),Y[d]) for d in ids}))
print('  POSF alone               = %.4f'%off({d:rho(POSF[d],Y[d]) for d in ids}))

# ---- C1: transductive completion with k anchors, scored on HELD-OUT positions ----
def transduct(d,k,mode='even',seed=None):
    pos=POS[d]; y=Y[d]
    ok=np.isfinite(pos)&np.isfinite(y)
    if ok.sum()<80: return None
    up=np.unique(pos[ok])
    if len(up)<k+10: return None
    if mode=='even':
        idx=np.round(np.linspace(0,len(up)-1,k)).astype(int)
        anch=up[np.unique(idx)]
    else:
        r=np.random.default_rng(seed)
        anch=np.sort(r.choice(up,k,replace=False))
    av={a:np.nanmean(y[ok][pos[ok]==a]) for a in anch}
    field=np.interp(pos[ok],sorted(av),[av[a] for a in sorted(av)])
    hold=~np.isin(pos[ok],anch)
    if hold.sum()<60: return None
    return dict(anch=anch, hold=hold, y=y[ok], pos=pos[ok],
                ens=ENS[d][ok], posf_b=POSFb[d][ok], st=ST[d][ok], field=field)

def eval_with_anchors(k, mode='even', combine='ens+posf', seed=0):
    vd={}
    for d in ids:
        r=transduct(d,k,mode,seed)
        if r is None: continue
        h=r['hold']; y=r['y'][h]
        f=zs(r['field'])[h]
        if combine=='ens+posf':  base=zs(r['ens'])+zs(r['posf_b'])
        elif combine=='ens':     base=zs(r['ens'])
        elif combine=='posf':    base=zs(r['posf_b'])
        else:                    base=np.zeros(h.sum())
        v=zs(base[h])+1.0*f
        s=rho(v,y)
        if s is not None: vd[d]=s
    return off(vd),vd

def eval_labels_only(k, mode='even', seed=0):
    """BASELINE: just the k anchor means, no zero-shot at all (constant elsewhere)"""
    vd={}
    for d in ids:
        r=transduct(d,k,mode,seed)
        if r is None: continue
        h=r['hold']; y=r['y'][h]
        f=zs(r['field'])[h]
        s=rho(f,y)
        if s is not None: vd[d]=s
    return off(vd),vd

print()
print('=== C1: transductive completion (k equally-spaced anchors), scored on HELD-OUT positions ===')
print('%-6s %14s %14s %14s'%('k','labels only','zero-shot+anch','gain'))
res={}
for k in [0,5,10,20,30]:
    if k==0:
        o0=off({d:rho(zs(ENS[d])+zs(POSFb[d]),Y[d]) for d in ids})
        res[0]=(o0,None); print('%-6d %14s %14.4f %14s'%(0,'-',o0,'-'))
        continue
    ol,_=eval_labels_only(k)
    oz,vd=eval_with_anchors(k)
    res[k]=(oz,vd)
    print('%-6d %14.4f %14.4f %+14.4f'%(k,ol,oz,oz-ol))

print()
print('=== C2: NEGATIVE CONTROL - random anchors instead of equally spaced ===')
for k in [10,20]:
    rr=[eval_with_anchors(k,'random',seed=s)[0] for s in range(5)]
    print('  k=%d even=%.4f  random=%.4f+-%.4f'%(k,res[k][0],np.mean(rr),np.std(rr)))

print()
print('=== C3: is the gain from interpolation or just from having k labels anywhere? ===')
# anchors but use GLOBAL mean of anchors (no interpolation -> no position structure)
def eval_anchor_mean(k,seed=0):
    vd={}
    for d in ids:
        r=transduct(d,k,'even',seed)
        if r is None: continue
        h=r['hold']; y=r['y'][h]
        f=np.full(h.sum(), r['field'][~h].mean())
        s=rho(zs(zs(r['ens'])+zs(r['posf_b']))[h]+0*f,y) if np.std(f)>1e-12 else None
        if s is not None: vd[d]=s
    return off(vd)
print('  k=20 with flat anchor mean (no interpolation) = %.4f'%eval_anchor_mean(20))

print()
print('=== C4: paired significance, k=20 vs PoET on same assays ===')
vd_poet={d:rho(RZ['PoET'][d],Y[d]) for d in ids}
a=[];b=[]
for d in ids:
    if d in res[20][1] and vd_poet.get(d) is not None:
        a.append(res[20][1][d]); b.append(vd_poet[d])
a=np.array(a);b=np.array(b);w=wilcoxon(a-b)
print('  n=%d  median diff=%+.4f  p=%.3g  wins %d/%d'%(len(a),np.median(a-b),w.pvalue,(a>b).sum(),len(a)))
print('  median: ours %.4f vs PoET %.4f'%(np.median(a),np.median(b)))
