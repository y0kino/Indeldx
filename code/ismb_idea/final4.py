# -*- coding: utf-8 -*-
import sys; sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
S=load(); B=build(S)
ids=S['ids']; Y=S['Y']; RZ=B['RZ']; ST=B['ST']; MODS=S['MODS']; POS=S['POS']; DLEN=S['DLEN']; meta=S['meta']
rng=np.random.default_rng(99)
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None
def off(vd):
    c={k:float(v) for k,v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c,S['meta'])
def zs(v):
    v=np.asarray(v,float); s=np.nanstd(v); return (v-np.nanmean(v))/(s if s>1e-9 else 1)
def rk1(v): return pd.Series(np.asarray(v,float)).rank(pct=True).fillna(0.5).values
ENS={d:np.nanmean(np.vstack([RZ[m][d] for m in MODS]),axis=0) for d in ids}
def pospart(d,v): return pd.Series(v).groupby(POS[d]).transform('mean').values
POSF={d:np.nanmean(np.vstack([rk1(RZ['PoET'][d]),rk1(ST[d]),rk1(ENS[d])]),axis=0) for d in ids}
BASE={d:zs(ENS[d])+zs(pospart(d,POSF[d])) for d in ids}
def ax_rho(d,v):
    ok=np.isfinite(POS[d])&np.isfinite(Y[d])
    if ok.sum()<60: return None,None
    df=pd.DataFrame({'p':POS[d][ok],'v':v[ok],'y':Y[d][ok]})
    g=df.groupby('p')[['v','y']].mean()
    rp=spearmanr(g.v,g.y).statistic if len(g)>10 else None
    dv=df.v-df.groupby('p')['v'].transform('mean'); dy=df.y-df.groupby('p')['y'].transform('mean')
    re_=spearmanr(dv,dy).statistic if dv.std()>1e-12 and dy.std()>1e-12 else None
    return (rp if rp==rp else None),(re_ if re_ is not None and re_==re_ else None)

# precompute axes
P={m:{} for m in MODS}; E={m:{} for m in MODS}
for m in MODS:
    for d in ids:
        a,b=ax_rho(d,RZ[m][d])
        if a is not None: P[m][d]=a
        if b is not None: E[m][d]=b
OFF={m:off({d:rho(RZ[m][d],Y[d]) for d in ids}) for m in MODS}

print('=== A. bootstrap CI: rank corr(official, position) vs (official, edit) ===')
bs_pos=[];bs_edit=[];bs_diff=[]
for _ in range(200):
    pick=[ids[i] for i in rng.integers(0,len(ids),len(ids))]
    o=[off({d:rho(RZ[m][d],Y[d]) for d in pick}) if True else None for m in MODS]
    pv=[];ev=[]
    for m in MODS:
        pp=[P[m][d] for d in pick if d in P[m]]
        ee=[E[m][d] for d in pick if d in E[m]]
        pv.append(np.median(pp) if pp else np.nan); ev.append(np.median(ee) if ee else np.nan)
    pv=np.array(pv);ev=np.array(ev);o=np.array(o)
    ok=~np.isnan(pv)&~np.isnan(o); ok2=~np.isnan(ev)&~np.isnan(o)
    if ok.sum()>5 and ok2.sum()>5:
        a=spearmanr(o[ok],pv[ok]).statistic; b=spearmanr(o[ok2],ev[ok2]).statistic
        bs_pos.append(a);bs_edit.append(b);bs_diff.append(a-b)
bs_pos=np.array(bs_pos);bs_edit=np.array(bs_edit);bs_diff=np.array(bs_diff)
print('  rank corr(official, position): point %.3f  95%% CI [%.3f, %.3f]'%(
   spearmanr([OFF[m] for m in MODS],[np.median(list(P[m].values())) for m in MODS]).statistic,
   np.percentile(bs_pos,2.5),np.percentile(bs_pos,97.5)))
print('  rank corr(official, edit):     point %.3f  95%% CI [%.3f, %.3f]'%(
   spearmanr([OFF[m] for m in MODS],[np.median(list(E[m].values())) for m in MODS]).statistic,
   np.percentile(bs_edit,2.5),np.percentile(bs_edit,97.5)))
print('  difference (pos - edit):   median %.3f  95%% CI [%.3f, %.3f]  frac>0: %.3f'%(
   np.median(bs_diff),np.percentile(bs_diff,2.5),np.percentile(bs_diff,97.5),(bs_diff>0).mean()))

print()
print('=== B. PoET advantage split: position vs edit ===')
pm=np.median(list(P['PoET'].values())); em=np.median(list(E['PoET'].values()))
zpm=np.median([np.median(list(P[m].values())) for m in MODS]); zem=np.median([np.median(list(E[m].values())) for m in MODS])
print('  PoET position %.3f vs field median %.3f  -> +%.3f'%(pm,zpm,pm-zpm))
print('  PoET edit     %.3f vs field median %.3f  -> %+.3f'%(em,zem,em-zem))

print()
print('=== C. final method table with paired tests (official protocol) ===')
def P_(vd): return off(vd)
cfgs={
 'PoET (published #1)': {d:rho(RZ['PoET'][d],Y[d]) for d in ids},
 '24-model ensemble':   {d:rho(ENS[d],Y[d]) for d in ids},
 'ENS + struct pos':    {d:rho(zs(ENS[d])+zs(pospart(d,ST[d])),Y[d]) for d in ids},
 'ENS + position field':{d:rho(BASE[d],Y[d]) for d in ids},
}
for k,v in cfgs.items(): print('  %-24s %.4f'%(k,P_(v)))
print()
print('  paired vs PoET:')
for k,v in cfgs.items():
    if k.startswith('PoET'): continue
    a=[];b=[]
    for d in ids:
        if v.get(d) is not None and cfgs['PoET (published #1)'].get(d) is not None:
            a.append(v[d]);b.append(cfgs['PoET (published #1)'][d])
    a=np.array(a);b=np.array(b)
    print('    %-24s %+.4f  p=%.3g  wins %d/%d'%(k,np.median(a-b),wilcoxon(a-b).pvalue,(a>b).sum(),len(a)))
json.dump(dict(
  poet_split=dict(pos=float(pm),pos_field=float(zpm),pos_adv=float(pm-zpm),
                  edit=float(em),edit_field=float(zem),edit_adv=float(em-zem)),
  rank_corr_pos=dict(point=float(spearmanr([OFF[m] for m in MODS],[np.median(list(P[m].values())) for m in MODS]).statistic),
                     lo=float(np.percentile(bs_pos,2.5)),hi=float(np.percentile(bs_pos,97.5))),
  rank_corr_edit=dict(point=float(spearmanr([OFF[m] for m in MODS],[np.median(list(E[m].values())) for m in MODS]).statistic),
                      lo=float(np.percentile(bs_edit,2.5)),hi=float(np.percentile(bs_edit,97.5))),
  diff=dict(med=float(np.median(bs_diff)),lo=float(np.percentile(bs_diff,2.5)),hi=float(np.percentile(bs_diff,97.5))),
  table={k:float(P_(v)) for k,v in cfgs.items()}),open('FINAL_INFER.json','w'),indent=2)
print()
print('saved FINAL_INFER.json')
