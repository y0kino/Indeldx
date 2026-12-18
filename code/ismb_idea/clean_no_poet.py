# -*- coding: utf-8 -*-
"""CLEAN re-run: PoET removed from the ensemble and from candidate extras.

The published PoET number is kept only as an external reference, never as an input.
"""
import sys
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from core import *
import numpy as np, pandas as pd, json, warnings
from scipy.stats import spearmanr, wilcoxon
from collections import Counter

warnings.filterwarnings('ignore')
S = load(); B = build(S)
ids = S['ids']; Y = S['Y']; RZ = B['RZ']; ST = B['ST']; POS = S['POS']
MODS_CLEAN = [m for m in S['MODS'] if m != 'PoET']
print('models used:', len(MODS_CLEAN), '(PoET excluded:', 'PoET' not in MODS_CLEAN, ')')


def zs(v):
    v = np.asarray(v, float); s = np.nanstd(v)
    return (v - np.nanmean(v)) / (s if s > 1e-9 else 1)


def pospart(d, v):
    return pd.Series(v).groupby(POS[d]).transform('mean').values


def rho(v, y):
    m = np.isfinite(v) & np.isfinite(y)
    if m.sum() < 30:
        return None
    s = spearmanr(v[m], y[m]).statistic
    return s if s == s else None


def off(vd):
    c = {k: float(v) for k, v in vd.items() if v is not None and np.isscalar(v) and np.isfinite(v)}
    return official(c, S['meta'])


ENS = {d: np.nanmean(np.vstack([RZ[m][d] for m in MODS_CLEAN]), axis=0) for d in ids}
ENSP = {d: pospart(d, ENS[d]) for d in ids}
STP = {d: pospart(d, ST[d]) for d in ids}
ENS_EDIT = {d: ENS[d] - ENSP[d] for d in ids}

EXTRAS = ['Progen2_medium', 'Progen2_base', 'Progen2_large', 'Progen2_small',
          'RITA_l', 'RITA_xl', 'Tranception_M_no_retrieval', 'Tranception_L_no_retrieval']
EXTRAS = [m for m in EXTRAS if m in RZ]
EXF = {m: {d: pospart(d, RZ[m][d]) for d in ids} for m in EXTRAS}
EXFULL = {m: {d: RZ[m][d] for d in ids} for m in EXTRAS}
BETAS = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4]

CANDS = [('none', None, 'pos')]
for m in EXTRAS:
    CANDS.append((m, m, 'pos'))
    CANDS.append((m, m, 'full'))

sc = {}
for d in ids:
    for name, m, mode in CANDS:
        base = zs(ENSP[d]) + zs(STP[d])
        if m is not None:
            base = base + zs((EXF if mode == 'pos' else EXFULL)[m][d])
        for b in BETAS:
            sc[(d, name, mode, b)] = rho(base + b * zs(ENS_EDIT[d]), Y[d])

print('=== nested LOO, PoET excluded everywhere ===')
best_cfg = {}
for d in ids:
    best = None
    for name, m, mode in CANDS:
        for b in BETAS:
            vals = np.array([sc[(x, name, mode, b)] if sc[(x, name, mode, b)] is not None else np.nan
                             for x in ids if x != d], float)
            mu = np.nanmean(vals)
            if best is None or mu > best[0]:
                best = (mu, (name, mode, b))
    best_cfg[d] = best[1]
loo = {d: sc[(d,) + best_cfg[d]] for d in ids}
print('  choices:', Counter(best_cfg.values()).most_common(5))
nested = float(off(loo))
print('  NESTED-LOO official = %.4f' % nested)

print()
print('=== fixed reference configs (PoET-free) ===')
refs = {}
for nm, cfg in [('ENSpos+STpos only b.0', ('none', 'pos', 0.0)),
                ('ENSpos+STpos only b.2', ('none', 'pos', 0.2)),
                ('ENSpos+STpos only b.4', ('none', 'pos', 0.4)),
                ('ENSpos+STpos+ProgenM b.2', ('Progen2_medium', 'pos', 0.2)),
                ('ENSpos+STpos+ProgenM b.4', ('Progen2_medium', 'pos', 0.4)),
                ('ENSpos+STpos+RITAl b.2', ('RITA_l', 'pos', 0.2))]:
    if cfg[0] == 'none' or cfg[0] in EXTRAS:
        v = float(off({d: sc[(d,) + cfg] for d in ids}))
        refs[nm] = v
        print('  %-32s %.4f' % (nm, v))

poet = {d: rho(RZ['PoET'][d], Y[d]) for d in ids}
poet_off = float(off(poet))
print()
print('  reference: published PoET official = %.4f (external only, never an input)' % poet_off)
print('  ENS(no PoET) alone = %.4f' % float(off({d: rho(ENS[d], Y[d]) for d in ids})))

a2, b2 = [], []
for d in ids:
    if loo.get(d) is not None and poet.get(d) is not None:
        a2.append(loo[d]); b2.append(poet[d])
a2 = np.array(a2); b2 = np.array(b2)
d_med = float(np.median(a2 - b2))
p = float(wilcoxon(a2 - b2).pvalue)
print()
print('  CLEAN nested-LOO vs PoET: %+.4f  p=%.3g  wins %d/%d' % (d_med, p, int((a2 > b2).sum()), len(a2)))

json.dump({'poet_excluded_from_everything': True,
           'n_models': len(MODS_CLEAN),
           'nested_loo_official': nested,
           'choices': {str(k): v for k, v in Counter(best_cfg.values()).items()},
           'fixed_refs': refs,
           'poet_external_official': poet_off,
           'delta_vs_poet_median': d_med,
           'p_vs_poet': p,
           'wins': int((a2 > b2).sum()), 'n': len(a2)},
          open('CLEAN_NO_POET.json', 'w'), indent=2)