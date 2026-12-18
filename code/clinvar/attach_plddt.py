"""Map gene symbols to UniProt accessions via the UniProt REST search API,
then attach AlphaFold pLDDT to every ClinVar in-frame indel record.
"""
import json
import os
import ssl
import time
import urllib.parse
import urllib.request

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
CACHE = os.path.join(OUT, "uniprot_map.json")


def get(url, tries=4, timeout=120):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception:                                      # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def gene_to_uniprot(gene):
    q = urllib.parse.urlencode({
        "query": 'gene_exact:%s AND organism_id:9606 AND reviewed:true' % gene,
        "format": "json", "size": 1, "fields": "accession,gene_names,length"})
    raw = get("https://rest.uniprot.org/uniprotkb/search?" + q)
    if not raw:
        return None
    try:
        d = json.loads(raw)
    except Exception:                                          # noqa: BLE001
        return None
    res = d.get("results") or []
    if not res:
        return None
    return res[0].get("primaryAccession")


def plddt_for(up, cache_dir):
    path = os.path.join(cache_dir, up + ".pdb")
    if not os.path.exists(path):
        meta = get("https://alphafold.ebi.ac.uk/api/prediction/" + up, tries=3)
        if not meta:
            return None
        try:
            j = json.loads(meta)
        except Exception:                                      # noqa: BLE001
            return None
        if not j:
            return None
        raw = get(j[0]["pdbUrl"], tries=3, timeout=180)
        if not raw:
            return None
        with open(path, "wb") as f:
            f.write(raw)
    per = {}
    with open(path, "r", errors="replace") as f:
        for line in f:
            if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                continue
            try:
                per[int(line[22:26])] = float(line[60:66])
            except ValueError:
                continue
    return per or None


def main():
    from collections import Counter
    rows = json.load(open(os.path.join(OUT, "clinvar_all.json")))
    cnt = Counter(r["gene"] for r in rows)
    genes = sorted([g for g, n in cnt.items() if n >= 2])
    print("unique genes kept (n>=2):", len(genes), flush=True)

    umap = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    for i, g in enumerate(genes):
        if g in umap:
            continue
        up = gene_to_uniprot(g)
        umap[g] = up
        if i % 20 == 0:
            json.dump(umap, open(CACHE, "w"), indent=1)
            print("  mapped %d/%d (hits %d)" % (i, len(genes),
                  sum(1 for v in umap.values() if v)), flush=True)
        time.sleep(0.10)
    json.dump(umap, open(CACHE, "w"), indent=1)
    print("mapped:", sum(1 for v in umap.values() if v), "/", len(umap), flush=True)

    cache_dir = os.path.join(OUT, "af_pdb")
    os.makedirs(cache_dir, exist_ok=True)
    have = [g for g in genes if umap.get(g)]
    keep = []
    by_gene = {}
    for r in rows:
        by_gene.setdefault(r["gene"], []).append(r)
    for gi, g in enumerate(have):
        pl = plddt_for(umap[g], cache_dir)
        if not pl:
            continue
        for r in by_gene.get(g, []):
            vals = [pl[p] for p in range(r["pos_start"], r["pos_end"] + 1) if p in pl]
            if not vals:
                continue
            r2 = dict(r)
            r2["uniprot"] = umap[g]
            r2["plddt"] = float(np.mean(vals))
            r2["n_ca_total"] = len(pl)
            keep.append(r2)
        if gi % 20 == 0:
            json.dump(keep, open(os.path.join(OUT, "clinvar_plddt_partial.json"), "w"))
            print("  plddt %d/%d  records=%d" % (gi, len(have), len(keep)), flush=True)

    json.dump(keep, open(os.path.join(OUT, "clinvar_plddt_all.json"), "w"), indent=1)
    pat = np.array([r["plddt"] for r in keep if r["label"] == "pathogenic"])
    ben = np.array([r["plddt"] for r in keep if r["label"] == "benign"])
    print("\nkept", len(keep), "pathogenic", len(pat), "benign", len(ben))
    if len(pat) > 10 and len(ben) > 10:
        from scipy import stats
        print("path mean %.2f med %.2f | ben mean %.2f med %.2f" %
              (pat.mean(), np.median(pat), ben.mean(), np.median(ben)))
        u = stats.mannwhitneyu(pat, ben, alternative="two-sided")
        print("MWU U=%.1f p=%.3g" % (u.statistic, u.pvalue))
        pooled = np.concatenate([pat, ben]).std()
        print("effect %.2f SD" % ((pat.mean() - ben.mean()) / pooled))


if __name__ == "__main__":
    main()
