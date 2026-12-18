"""Head-to-head on the same variants.

Cannon et al. 2023 benchmarked nine in-frame-indel pathogenicity tools on 3,964
variants. Their per-variant table is public, so the honest comparison is to score
the same variants with our criterion and put it beside their numbers, rather than
quoting their AUCs from a different dataset.

Our criterion needs only the affected residues' AlphaFold confidence, which we
derive from the genomic coordinates plus the transcript, so the two sides see
exactly the same records.
"""
import io
import json
import os
import re
import ssl
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

# tools whose higher score means more pathogenic, and those where lower does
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
        return float("nan"), n0 + n1
    r = stats.rankdata(s)
    return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), n1 + n0


def load_cannon():
    df = pd.read_excel(os.path.join(HERE, "cannon_variants.xlsx"), header=None)
    body = df.iloc[5:].copy()
    cols = df.iloc[4].tolist()
    body.columns = [str(c) for c in cols]
    body = body[body["CHROM"].notna()]
    keep = ["CHROM", "start-b37", "stop-b37", "REF", "ALT", "Consequence",
            "SYMBOL", "Pathogenicity category", "DDD subset (n=151)",
            "CADD", "CAPICE", "FATHMM-indel", "MutPredIndel",
            "MutationTaster2021", "PROVEAN", "SIFT-indel", "VEST-indel", "VVP"]
    body = body[[c for c in keep if c in body.columns]]
    return body


def main():
    df = load_cannon()
    print("rows", len(df))
    y = (df["Pathogenicity category"].astype(str).str.strip() == "P/LP").astype(int).values
    print("P/LP %d  B/LB %d" % (y.sum(), (y == 0).sum()))

    out = []
    print("\nauthor-reported tools, recomputed on their own table:")
    for tool, higher in HIGHER_BAD.items():
        if tool not in df.columns:
            continue
        v = df[tool]
        if higher is None:              # categorical
            s = v.astype(str).str.lower()
            score = np.where(s.str.contains("damag|deleter|pathog"), 1.0,
                             np.where(s.str.contains("benign|neutral|toler"),
                                      0.0, np.nan))
        else:
            score = pd.to_numeric(v, errors="coerce").values.astype(float)
            if not higher:
                score = -score
        a, n = auroc(score, y)
        print("  %-20s AUROC %.3f  n=%d" % (tool, a, n))
        out.append({"tool": tool, "auroc": a, "n": n, "kind": "published"})

    # DDD subset, the novel set free of training contamination
    ddd = df["DDD subset (n=151)"].astype(str).str.strip().str.lower() == "yes"
    if ddd.sum() > 20:
        print("\nDDD novel subset (n=%d):" % ddd.sum())
        for tool, higher in HIGHER_BAD.items():
            if tool not in df.columns:
                continue
            v = df[tool]
            if higher is None:
                s = v.astype(str).str.lower()
                score = np.where(s.str.contains("damag|deleter|pathog"), 1.0,
                                 np.where(s.str.contains("benign|neutral|toler"),
                                          0.0, np.nan))
            else:
                score = pd.to_numeric(v, errors="coerce").values.astype(float)
                if not higher:
                    score = -score
            a, n = auroc(score[ddd.values], y[ddd.values])
            print("  %-20s AUROC %.3f  n=%d" % (tool, a, n))

    json.dump(out, open(os.path.join(HERE, "cannon_recomputed.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
