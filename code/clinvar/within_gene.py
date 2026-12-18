"""Within-gene test: does pLDDT discriminate pathogenic from benign in-frame
indels once the gene is held fixed?

The pooled AUROC (0.894) is nearly matched by a gene-mean baseline (0.887),
which means the pooled number could be entirely a between-gene effect: genes
whose proteins are mostly well-folded might simply be annotated differently.
The honest test is within-gene, and the honest summary is the distribution of
per-gene AUROCs over genes that contain both classes.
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


def main():
    rows = json.load(open(os.path.join(HERE, "clinvar_plddt_all.json")))
    rows = [r for r in rows if np.isfinite(r.get("plddt", np.nan))]
    genes = np.array([r["gene"] for r in rows])
    y = np.array([1 if r["label"] == "pathogenic" else 0 for r in rows])
    p = np.array([r["plddt"] for r in rows])

    print("pooled n=%d  pathogenic=%d  benign=%d" % (len(rows), y.sum(), (y == 0).sum()))
    print("pooled AUROC %.3f" % auroc(p, y))

    per = []
    for g in sorted(set(genes)):
        m = genes == g
        if y[m].sum() < 3 or (y[m] == 0).sum() < 3:
            continue
        a = auroc(p[m], y[m])
        per.append((g, a, int(y[m].sum()), int((y[m] == 0).sum())))

    if not per:
        print("\nNo gene has >=3 of each class; within-gene test impossible.")
        return

    arr = np.array([t[1] for t in per])
    print("\ngenes with >=3 of each class: %d" % len(per))
    print("median per-gene AUROC %.3f" % np.median(arr))
    print("mean   per-gene AUROC %.3f" % arr.mean())
    print("genes with AUROC > 0.5: %d/%d" % (int((arr > 0.5).sum()), len(arr)))
    # sign test against 0.5
    k = int((arr > 0.5).sum())
    n = len(arr)
    pv = stats.binomtest(k, n, 0.5, alternative="greater").pvalue
    print("sign test p=%.3g" % pv)
    # Wilcoxon on per-gene AUROC vs 0.5
    try:
        w = stats.wilcoxon(arr - 0.5, alternative="greater")
        print("Wilcoxon p=%.3g" % w.pvalue)
    except Exception:                                          # noqa: BLE001
        pass

    print("\nper-gene detail (n>=3 each):")
    for g, a, np_, nb in sorted(per, key=lambda t: -t[1]):
        print("  %-10s AUROC=%.3f  path=%3d ben=%3d" % (g, a, np_, nb))


if __name__ == "__main__":
    main()
