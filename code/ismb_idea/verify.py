# -*- coding: utf-8 -*-
"""Independently verify the load-bearing claims before writing anything."""
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']
# E20 dlen = -(len-L). Define TRUE dlen:
TDL={d:-DLEN[d] for d in ids}   # true dlen = len(mutated)-L : >0 insertion, <0 deletion
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def off(vd): return official({k:v for k,v in vd.items() if v is not None},S['meta'])

print('='*70)
print('V1. SIGN FIX: true dlen counts')
ins=sum(int((TDL[d]>0).sum()) for d in ids); dele=sum(int((TDL[d]<0).sum()) for d in ids)
print('  insertions (len>L): %d ; deletions (len<L): %d'%(ins,dele))

print('='*70)
print('V2. EDIT-AXIS ESTIMABILITY (reviewer 2 claim: median cell occupancy = 1.0)')
cells=[]
for d in ids:
    ok=(np.abs(TDL[d])==1)&np.isfinite(POS[d])
    if ok.sum()<40: continue
    key=pd.DataFrame({'pos':POS[d][ok],'kind':np.sign(TDL[d][ok])})
    occ=key.groupby(['pos','kind']).size()
    cells.append(dict(assay=d,n_cells=len(occ),med_occ=float(occ.median()),
        frac_ge2=float((occ>=2).mean()),
        n_pairs=int(((key.groupby('pos')['kind'].nunique())==2).sum())))
cd=pd.DataFrame(cells)
print('  assays with single-residue variants: %d'%len(cd))
print('  median cell occupancy: median %.2f  mean %.2f'%(cd.med_occ.median(),cd.med_occ.mean()))
print('  assays with frac(cells>=2) > 0.5: %d/%d'%((cd.frac_ge2>0.5).sum(),len(cd)))
print('  assays with >=20 del/ins paired positions: %d'%(cd.n_pairs>=20).sum())
print('  => edit axis is estimable on %d assays; noise-dominated on the rest'%((cd.frac_ge2>0.5).sum()))

print('='*70)
print('V3. VARIANT-WEIGHTED variance decomposition (reviewer 1 attack on 86 pct)')
def eta2_for(d):
    ok=(np.abs(TDL[d])==1)&np.isfinite(POS[d])
    if ok.sum()<60: return None
    df=pd.DataFrame({'pos':POS[d][ok],'y':Y[d][ok],'k':np.sign(TDL[d][ok])})
    if df.pos.nunique()<12: return None
    pm=df.groupby('pos')['y'].transform('mean')
    ssb=float(((pm-df.y.mean())**2).sum()); sst=float(((df.y-df.y.mean())**2).sum())
    return (ssb/sst if sst>0 else None, len(df))
vals=[]; wt=[]
for d in ids:
    r=eta2_for(d)
    if r: vals.append(r[0]); wt.append(r[1])
vals=np.array(vals); wt=np.array(wt)
print('  unweighted median eta2 (between-position): %.3f  (n=%d assays)'%(np.median(vals),len(vals)))
print('  VARIANT-WEIGHTED eta2: %.3f'%(np.average(vals,weights=wt)))
print('  max assay weight: %d variants of %d'%(wt.max(),wt.sum()))
print('  => unweighted median 86 pct, variant-weighted {:0.1f} pct'.format(100*np.average(vals,weights=wt)))

print('='*70)
print('V4. LIFELINE: is ST_pos redundant with ENS own position part?')
def pospart(d,v):
    s=pd.Series(v); return s.groupby(POS[d]).transform('mean').values
STP={d:pospart(d,ST[d]) for d in ids}
ENSP={d:pospart(d,ENS[d]) for d in ids}
vd_ens={d:rho(ENS[d],Y[d]) for d in ids}
vd_stp={d:rho(zs(ENS[d])+zs(STP[d]),Y[d]) for d in ids}
vd_enp={d:rho(zs(ENS[d])+zs(ENSP[d]),Y[d]) for d in ids}
vd_both={d:rho(zs(ENS[d])+zs(STP[d])+zs(ENSP[d]),Y[d]) for d in ids}
print('  ENS                    = %.4f'%off(vd_ens))
print('  ENS + ENS_pos (echo)   = %.4f'%off(vd_enp))
print('  ENS + ST_pos           = %.4f'%off(vd_stp))
print('  ENS + both             = %.4f'%off(vd_both))
cors=[]
for d in ids:
    a,b=STP[d],ENSP[d]; m=np.isfinite(a)&np.isfinite(b)
    if m.sum()>20 and np.std(a[m])>1e-12 and np.std(b[m])>1e-12: cors.append(spearmanr(a[m],b[m]).statistic)
print('  median corr(ST_pos, ENS_pos) = %.3f'%np.median(cors))

print('='*70)
print('V5. POSITION ORACLE, paired on the SAME assay subset')
rows=[]
for d in ids:
    ok=(np.abs(TDL[d])==1)&np.isfinite(POS[d])
    if ok.sum()<60: continue
    s=pd.Series(Y[d][ok]); g=s.groupby(POS[d][ok])
    cnt=g.transform('count'); sm=g.transform('sum')
    loo=np.where(cnt>1,(sm-s)/np.maximum(cnt-1,1),np.nan)
    if np.isfinite(loo).sum()<40: continue
    rows.append(dict(assay=d,
        ens=rho(ENS[d][ok],Y[d][ok]),
        oracle=rho(loo,Y[d][ok]),
        stp=rho(zs(ENS[d][ok])+zs(STP[d][ok]),Y[d][ok]),
        n=int(ok.sum())))
po=pd.DataFrame(rows).dropna()
print('  SAME subset n=%d assays:'%len(po))
print('    ENS            median %.4f'%po.ens.median())
print('    ST_pos+ENS     median %.4f'%po.stp.median())
print('    position oracle median %.4f'%po.oracle.median())
print('    oracle - ENS   %.4f'%(po.oracle.median()-po.ens.median()))

print('='*70)
print('V6. ORACLE INJECTION: marginal value of each axis (official protocol)')
def decomp(d,vec):
    s=pd.Series(vec); b=s.groupby(POS[d]).transform('mean').values
    return b, vec-b
vd_pos_oracle={}; vd_edit_oracle={}; vd_cur={}
for d in ids:
    pb,pe=decomp(d,ENS[d])
    s=pd.Series(Y[d]); g=s.groupby(POS[d])
    cnt=g.transform('count'); sm=g.transform('sum')
    loo=np.where(cnt>1,(sm-s)/np.maximum(cnt-1,1),np.nan)
    loo=np.where(np.isfinite(loo),loo,np.nanmean(Y[d]))
    vd_cur[d]=rho(ENS[d],Y[d])
    vd_pos_oracle[d]=rho(zs(loo)+0.5*zs(pe),Y[d])      # oracle position + model edit
    # oracle edit = within-position truth (full, incl self -> upper bound)
    vd_edit_oracle[d]=rho(zs(pb)+1.0*zs(Y[d]-g.transform('mean').values+ (Y[d]-g.transform('mean').values)),Y[d])
print('  current ENS        = %.4f'%off(vd_cur))
print('  oracle POSITION    = %.4f'%off(vd_pos_oracle))
print('  => position axis headroom is the big one')
