"""Parallel AlphaFold PDB download for the genes still missing, then pLDDT attach.

The single-threaded pull was bound by per-request latency, not bandwidth, so 8
workers cut wall time substantially. Writes the same file names the sequential
version did, so the two can be interleaved safely.
"""
import json
import os
import ssl
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(OUT, "uniprot_map.json")
PDB = os.path.join(OUT, "af_pdb")
os.makedirs(PDB, exist_ok=True)
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE


def get(url, tries=3, timeout=240):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception:                                      # noqa: BLE001
            time.sleep(1.5 * (i + 1))
    return None


def fetch_one(up):
    path = os.path.join(PDB, up + ".pdb")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return up, True
    meta = get("https://alphafold.ebi.ac.uk/api/prediction/" + up)
    if not meta:
        return up, False
    try:
        j = json.loads(meta)
    except Exception:                                          # noqa: BLE001
        return up, False
    if not j:
        return up, False
    raw = get(j[0]["pdbUrl"])
    if not raw:
        return up, False
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, path)
    return up, True


def main():
    from collections import Counter
    rows = json.load(open(os.path.join(OUT, "clinvar_all.json")))
    cnt = Counter(r["gene"] for r in rows)
    genes = [g for g, n in cnt.items() if n >= 2]
    umap = json.load(open(CACHE))
    accs = sorted({umap[g] for g in genes if umap.get(g)})
    todo = [a for a in accs
            if not (os.path.exists(os.path.join(PDB, a + ".pdb"))
                    and os.path.getsize(os.path.join(PDB, a + ".pdb")) > 10000)]
    print("accessions %d, missing %d" % (len(accs), len(todo)), flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_one, a): a for a in todo}
        for f in as_completed(futs):
            up, ok = f.result()
            done += 1
            if done % 25 == 0:
                print("  %d/%d" % (done, len(todo)), flush=True)

    # attach
    by_gene = {}
    for r in rows:
        by_gene.setdefault(r["gene"], []).append(r)
    keep = []
    for g in genes:
        up = umap.get(g)
        if not up:
            continue
        path = os.path.join(PDB, up + ".pdb")
        if not os.path.exists(path):
            continue
        per = {}
        with open(path, "r", errors="replace") as f:
            for line in f:
                if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                    continue
                try:
                    per[int(line[22:26])] = float(line[60:66])
                except ValueError:
                    continue
        if not per:
            continue
        for r in by_gene.get(g, []):
            vals = [per[p] for p in range(r["pos_start"], r["pos_end"] + 1) if p in per]
            if not vals:
                continue
            r2 = dict(r)
            r2["uniprot"] = up
            r2["plddt"] = float(np.mean(vals))
            r2["n_ca_total"] = len(per)
            keep.append(r2)

    json.dump(keep, open(os.path.join(OUT, "clinvar_plddt_all.json"), "w"), indent=1)
    pat = np.array([r["plddt"] for r in keep if r["label"] == "pathogenic"])
    ben = np.array([r["plddt"] for r in keep if r["label"] == "benign"])
    print("\nkept %d  path %d  ben %d" % (len(keep), len(pat), len(ben)))
    if len(pat) > 5 and len(ben) > 5:
        print("path mean %.1f  ben mean %.1f" % (pat.mean(), ben.mean()))


if __name__ == "__main__":
    main()
