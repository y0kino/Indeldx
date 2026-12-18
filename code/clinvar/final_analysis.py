"""Final clinical analysis: assemble the numbers that go into the paper.

Produces, in one pass:
  1. the pooled AUROC of every available scorer, with bootstrap CI
  2. the within-gene comparison on genes that contain both classes
  3. the gene-mean baseline, to show the pooled gain is not a gene artefact
  4. a calibration view: pathogenic rate in pLDDT bins, which is what a reader
     actually needs before trusting the rule as a criterion
  5. a text summary written to results.txt
"""
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))


def auroc(s, l):
    s = np.asarray(s, float)
    l = np.asarray(l)
    ok = np.isfinite(s)
    s, l = s[ok], l[ok]
    n1, n0 = int((l == 1).sum()), int((l == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(s)
    return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(s, l, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    s = np.asarray(s, float)
    l = np.asarray(l)
    ok = np.isfinite(s)
    s, l = s[ok], l[ok]
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(s), len(s))
        a = auroc(s[i], l[i])
        if np.isfinite(a):
            vals.append(a)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    base = json.load(open(os.path.join(HERE, "clinvar_plddt_all.json")))
    base = [r for r in base if np.isfinite(r.get("plddt", np.nan))]

    esm_path = os.path.join(HERE, "clinvar_esm2.json")
    if not os.path.exists(esm_path):
        esm_path = os.path.join(HERE, "clinvar_esm2_partial.json")
    esm = {}
    if os.path.exists(esm_path):
        for r in json.load(open(esm_path)):
            key = (r.get("gene"), r.get("protein_change"), r.get("pos_start"))
            esm[key] = r

    rows = []
    for r in base:
        key = (r.get("gene"), r.get("protein_change"), r.get("pos_start"))
        e = esm.get(key)
        if e is None:
            continue
        r2 = dict(r)
        r2["esm2"] = e.get("esm2_score", np.nan)
        rows.append(r2)

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out("records with both pLDDT and ESM2: %d" % len(rows))
    if not rows:
        json.dump({"note": "esm2 not finished"}, open(os.path.join(HERE, "results.json"), "w"))
        open(os.path.join(HERE, "results.txt"), "w").write("\n".join(lines))
        return

    y = np.array([1 if r["label"] == "pathogenic" else 0 for r in rows])
    p = np.array([r["plddt"] for r in rows])
    e = np.array([r["esm2"] for r in rows])
    genes = np.array([r["gene"] for r in rows])

    out("pathogenic %d   benign %d" % (y.sum(), (y == 0).sum()))
    out("")

    a, lo, hi = auroc(p, y), *boot(p, y)
    out("pLDDT   AUROC %.3f  95%% CI [%.3f, %.3f]" % (a, lo, hi))
    a2, lo2, hi2 = auroc(e, y), *boot(e, y)
    out("ESM2    AUROC %.3f  95%% CI [%.3f, %.3f]" % (a2, lo2, hi2))

    gene_mean = {}
    for g in set(genes):
        m = genes == g
        gene_mean[g] = float(p[m].mean())
    gm = np.array([gene_mean[g] for g in genes])
    a3 = auroc(gm, y)
    out("gene-mean pLDDT (confound) AUROC %.3f" % a3)

    pos = np.array([r["pos_start"] for r in rows], float)
    out("position index (control)    AUROC %.3f" % auroc(pos, y))
    rho = stats.spearmanr(p, e).statistic
    out("")
    out("Spearman(pLDDT, ESM2) = %.3f" % rho)

    # combined, equal-weight z-score
    z = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
    combo = z(p) + z(e)
    a4, lo4, hi4 = auroc(combo, y), *boot(combo, y)
    out("pLDDT + ESM2 equal weight AUROC %.3f  95%% CI [%.3f, %.3f]" % (a4, lo4, hi4))

    # within-gene
    out("")
    out("within-gene (genes with >=3 of each class):")
    per = []
    for g in sorted(set(genes)):
        m = genes == g
        if y[m].sum() < 3 or (y[m] == 0).sum() < 3:
            continue
        per.append((g, auroc(p[m], y[m]), auroc(e[m], y[m]),
                    int(y[m].sum()), int((y[m] == 0).sum())))
    if per:
        arr_p = np.array([t[1] for t in per])
        arr_e = np.array([t[2] for t in per])
        out("  genes %d   pLDDT median AUROC %.3f   ESM2 median AUROC %.3f"
            % (len(per), np.median(arr_p), np.median(arr_e)))
        out("  pLDDT above 0.5 in %d/%d genes" % (int((arr_p > 0.5).sum()), len(arr_p)))
        out("  ESM2  above 0.5 in %d/%d genes" % (int((arr_e > 0.5).sum()), len(arr_e)))
        for g, ap, ae, np_, nb in sorted(per, key=lambda t: -t[1]):
            out("    %-10s pLDDT %.3f  ESM2 %.3f  path=%2d ben=%2d" % (g, ap, ae, np_, nb))

    # calibration
    out("")
    out("pathogenic rate by pLDDT bin:")
    edges = [0, 50, 70, 80, 90, 100.1]
    for i in range(len(edges) - 1):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum() == 0:
            continue
        out("  %3d-%3d  n=%4d  pathogenic %.1f%%"
            % (edges[i], min(edges[i + 1], 100), m.sum(), 100 * y[m].mean()))

    res = {"n": len(rows), "n_path": int(y.sum()), "n_ben": int((y == 0).sum()),
           "auroc_plddt": a, "auroc_plddt_ci": [lo, hi],
           "auroc_esm2": a2, "auroc_esm2_ci": [lo2, hi2],
           "auroc_genemean": a3, "auroc_posindex": auroc(pos, y),
           "auroc_combo": a4, "corr_plddt_esm2": float(rho),
           "within_gene": [{"gene": g, "plddt": ap, "esm2": ae, "n_path": np_, "n_ben": nb}
                           for g, ap, ae, np_, nb in per]}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    open(os.path.join(HERE, "results.txt"), "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
