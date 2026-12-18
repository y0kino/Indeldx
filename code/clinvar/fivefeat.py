"""Compute the five structural site features for the Cannon benchmark variants
from the AlphaFold PDB files already cached, then ask whether the full five-feature
site score does better than pLDDT alone on the clinical task.

Feature definitions copied from results/E20_features.py so they stay identical
to the ones used in the main benchmark analysis.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
PDB = os.path.join(HERE, "af_pdb")


def load_ca(path):
    ca, bf, resi = [], [], []
    for line in open(path, errors="ignore"):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                ca.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                bf.append(float(line[60:66]))
                resi.append(int(line[22:26]))
            except ValueError:
                pass
    return np.array(ca), np.array(bf), np.array(resi)


def features_for(acc):
    p = os.path.join(PDB, acc + ".pdb")
    if not os.path.exists(p):
        return None
    ca, bf, resi = load_ca(p)
    if len(ca) < 20:
        return None
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
    burial8 = (d < 8.0).sum(1) - 1
    contact12 = (d < 12.0).sum(1) - 1
    cen = ca.mean(0)
    dcent = np.linalg.norm(ca - cen, axis=1)
    # flank pLDDT: mean of +-2 neighbours
    flank = bf.copy()
    n = len(bf)
    for i in range(n):
        lo, hi = max(0, i - 2), min(n, i + 3)
        flank[i] = bf[lo:hi].mean()
    return {"resi": resi, "plddt": bf, "plddt_flank": flank,
            "dcent_mean": dcent, "burial8": burial8, "contact12": contact12}


def main():
    raw = pd.read_excel(os.path.join(HERE, "cannon_variants.xlsx"), header=None)
    body = raw.iloc[5:].copy()
    body.columns = [str(c) for c in raw.iloc[4].tolist()]
    body = body[body["CHROM"].notna()].reset_index(drop=True)
    umap = json.load(open(os.path.join(HERE, "uniprot_map.json")))
    vcache = json.load(open(os.path.join(HERE, "vep_cache.json")))

    # signs: lower plddt/burial/contact -> more tolerant; higher dcent -> more tolerant
    vals = []
    cache = {}
    for _, r in body.iterrows():
        acc = umap.get(str(r["SYMBOL"]))
        if not acc:
            vals.append(None)
            continue
        if acc not in cache:
            cache[acc] = features_for(acc)
        f = cache[acc]
        if f is None:
            vals.append(None)
            continue
        k = "%s:%s_%s" % (r["CHROM"], r["start-b38"], r["stop-b38"])
        sp = vcache.get(k)
        if not sp:
            vals.append(None)
            continue
        a, b = sp
        m = (f["resi"] >= a) & (f["resi"] <= b)
        if not m.any():
            vals.append(None)
            continue
        row = {"plddt": f["plddt"][m].mean(),
               "plddt_flank": f["plddt_flank"][m].mean(),
               "dcent_mean": f["dcent_mean"][m].mean(),
               "burial8": f["burial8"][m].mean(),
               "contact12": f["contact12"][m].mean()}
        vals.append(row)

    ok = sum(1 for v in vals if v)
    print("feature rows", ok, "of", len(body))

    df = pd.DataFrame([v if v else {k: np.nan for k in
                      ["plddt", "plddt_flank", "dcent_mean", "burial8", "contact12"]}
                      for v in vals])
    df["y"] = (body["Pathogenicity category"].astype(str).str.strip() == "P/LP").astype(int).values
    df["ddd"] = (body["DDD subset (n=151)"].astype(str).str.strip().str.lower() == "yes").values
    df.to_pickle(os.path.join(HERE, "cannon_fivefeat.pkl"))

    def auc(s, l):
        s = np.asarray(s, float); l = np.asarray(l)
        k = np.isfinite(s) & np.isfinite(l)
        s, l = s[k], l[k]
        n1, n0 = int((l == 1).sum()), int((l == 0).sum())
        if n1 == 0 or n0 == 0:
            return float("nan")
        r = rankdata(s)
        return (r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

    for name, mask in (("all", np.isfinite(df["plddt"])),
                       ("ddd", np.isfinite(df["plddt"]) & df["ddd"].values)):
        l = df["y"].values[mask]
        print("===", name, int(mask.sum()))
        # single plddt used as clinical score (higher plddt -> more pathogenic)
        print("  plddt %.3f" % auc(df["plddt"].values[mask], l))
        # five-feature equal-weight z (all oriented so high = pathogenic)
        z = lambda x: (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)
        comp = (-z(df["plddt_flank"].values) - z(df["burial8"].values)
                - z(df["contact12"].values) + z(df["dcent_mean"].values)
                + z(df["plddt"].values)) / 5
        print("  five-feature z %.3f" % auc(comp[mask], l))
        # plddt + burial only
        comp2 = (-z(df["plddt"].values) - z(df["burial8"].values)) / 2
        print("  plddt+burial %.3f" % auc(comp2[mask], l))


if __name__ == "__main__":
    main()
