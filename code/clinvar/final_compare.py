"""Final head-to-head: our structural criterion against nine published
in-frame-indel pathogenicity tools on the same 3,964 variants.

Reported twice: on the full set, and on the DDD novel subset, which is the part
Cannon et al. used to remove training contamination. The second is the number
that matters, because most of the published tools saw ClinVar before.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))

HIGHER_BAD = {"CADD": True, "CAPICE": True, "FATHMM-indel": True,
              "MutPredIndel": True, "MutationTaster2021": None,
              "PROVEAN": False, "SIFT-indel": None, "VEST-indel": True,
              "VVP": True}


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
    v = []
    for _ in range(n):
        i = rng.integers(0, len(s), len(s))
        a = auroc(s[i], l[i])
        if np.isfinite(a):
            v.append(a)
    if not v:
        return float("nan"), float("nan")
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def tool_scores(df, tool):
    v = df[tool]
    if HIGHER_BAD[tool] is None:
        s = v.astype(str).str.lower()
        return np.where(s.str.contains("damag|deleter|pathog"), 1.0,
                        np.where(s.str.contains("benign|neutral|toler"), 0.0, np.nan))
    x = pd.to_numeric(v, errors="coerce").values.astype(float)
    return x if HIGHER_BAD[tool] else -x


def main():
    df = pd.read_excel(os.path.join(HERE, "cannon_variants.xlsx"), header=None)
    body = df.iloc[5:].copy()
    body.columns = [str(c) for c in df.iloc[4].tolist()]
    body = body[body["CHROM"].notna()].reset_index(drop=True)
    y = (body["Pathogenicity category"].astype(str).str.strip() == "P/LP").astype(int).values
    ddd = (body["DDD subset (n=151)"].astype(str).str.strip().str.lower() == "yes").values

    # our criterion, aligned to body rows by construction order in score_cannon
    ours_path = os.path.join(HERE, "cannon_plddt.json")
    if not os.path.exists(ours_path):
        print("ours not ready")
        return
    ours = json.load(open(ours_path))
    print("our criterion: scored %d of %d variants" % (len(ours), len(body)))

    # rebuild the mapping by gene+start the scoring script recorded
    idx = {}
    keys = ["%s:%s_%s" % (r["CHROM"], r["start-b38"], r["stop-b38"])
            for _, r in body.iterrows()]
    vcache = json.load(open(os.path.join(HERE, "vep_cache.json")))
    for i, k in enumerate(keys):
        span = vcache.get(k)
        if span:
            idx[(str(body.iloc[i]["SYMBOL"]), span[0])] = i

    o = np.full(len(body), np.nan)
    for r in ours:
        i = idx.get((r["gene"], r["start"]))
        if i is not None:
            o[i] = r["plddt"]

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    for name, mask in (("all variants", np.ones(len(body), bool)),
                       ("DDD novel subset", ddd)):
        yy = y[mask]
        out("=== %s  n=%d  (P/LP %d, B/LB %d)" % (name, mask.sum(), yy.sum(),
                                                  (yy == 0).sum()))
        rows = []
        a = auroc(o[mask], yy)
        if np.isfinite(a):
            lo, hi = boot(o[mask], yy)
            out("  %-20s AUROC %.3f  [%.3f, %.3f]   n=%d" %
                ("structural confidence", a, lo, hi, int(np.isfinite(o[mask] & np.isfinite(o[mask])).sum()) if False else int(np.sum(np.isfinite(o[mask])))))
            rows.append(("structural confidence", a))
        for tool in HIGHER_BAD:
            if tool not in body.columns:
                continue
            sc = tool_scores(body, tool)[mask]
            at = auroc(sc, yy)
            if np.isfinite(at):
                out("  %-20s AUROC %.3f   n=%d" % (tool, at, int(np.sum(np.isfinite(sc)))))
                rows.append((tool, at))
        if rows:
            ranked = sorted(rows, key=lambda t: -t[1])
            rank = [i for i, (n_, _) in enumerate(ranked, 1) if n_ == "structural confidence"]
            out("  rank of structural confidence: %d of %d" % (rank[0], len(rows)))
        out()

    open(os.path.join(HERE, "compare_results.txt"), "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
