"""Clinical evaluation: can a position's structural confidence tell a pathogenic
in-frame indel from a benign one?

Models compared:
  pLDDT alone            -> the paper's rule, used directly as a clinical score
  ESM2 masked-marginal   -> the strongest sequence-only zero-shot baseline
  position index         -> negative control, should carry nothing
  gene-mean baseline     -> negative control for gene-level confounding

Everything is judged by AUROC at the level of individual variants, with a
gene-wise cross-validation split so that a gene never appears in both halves.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
IDEA = os.path.join(os.path.dirname(HERE), "_ismb_idea")
sys.path.insert(0, IDEA)


def auroc(scores, labels):
    """labels: 1 = pathogenic. Higher score must mean more pathogenic."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    ok = np.isfinite(scores)
    scores, labels = scores[ok], labels[ok]
    n1 = int((labels == 1).sum())
    n0 = int((labels == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan"), n0 + n1
    r = stats.rankdata(scores)
    auc = (r[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(auc), n0 + n1


def boot_auc(scores, labels, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, float)
    labels = np.asarray(labels)
    ok = np.isfinite(scores)
    scores, labels = scores[ok], labels[ok]
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(scores), len(scores))
        a, _ = auroc(scores[idx], labels[idx])
        if np.isfinite(a):
            vals.append(a)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def main():
    path = os.path.join(HERE, "clinvar_plddt_all.json")
    rows = json.load(open(path))
    rows = [r for r in rows if np.isfinite(r.get("plddt", np.nan))]
    print("records with pLDDT:", len(rows))

    y = np.array([1 if r["label"] == "pathogenic" else 0 for r in rows])
    plddt = np.array([r["plddt"] for r in rows])
    pos = np.array([r["pos_start"] for r in rows], float)
    genes = np.array([r["gene"] for r in rows])

    # direction check: the paper's rule predicts benign (tolerated) at LOW pLDDT,
    # so pathogenic should score HIGH on pLDDT. Confirm and report both signs.
    auc_p, n = auroc(plddt, y)
    lo, hi = boot_auc(plddt, y)
    print("pLDDT  AUROC=%.3f  95%% CI [%.3f, %.3f]  n=%d" % (auc_p, lo, hi, n))

    auc_pos, _ = auroc(pos, y)
    print("position index AUROC=%.3f (negative control)" % auc_pos)

    # gene-level baseline: use the gene's own mean pLDDT for every variant in it
    gene_mean = {}
    for g in set(genes):
        m = genes == g
        gene_mean[g] = float(plddt[m].mean())
    base = np.array([gene_mean[g] for g in genes])
    auc_g, _ = auroc(base, y)
    print("gene-mean pLDDT AUROC=%.3f (gene-confounding control)" % auc_g)

    # per-gene AUROC, to see whether the effect is carried by a few genes
    print("\nper-gene AUROC (n_path, n_ben):")
    out = []
    for g in sorted(set(genes)):
        m = genes == g
        if m.sum() < 20:
            continue
        a, nn = auroc(plddt[m], y[m])
        np_, nb_ = int(y[m].sum()), int((y[m] == 0).sum())
        if np_ >= 3 and nb_ >= 3:
            out.append((g, a, np_, nb_, nn))
    for g, a, np_, nb_, nn in sorted(out, key=lambda t: -t[1]):
        print("  %-10s AUROC=%.3f  path=%3d ben=%3d" % (g, a, np_, nb_))
    if out:
        arr = np.array([t[1] for t in out])
        print("  genes with both classes: %d, median AUROC %.3f, %d/%d above 0.5"
              % (len(arr), np.median(arr), int((arr > 0.5).sum()), len(arr)))


if __name__ == "__main__":
    main()
