"""Score the Cannon benchmark variants with our structural-confidence criterion.

For each variant, map the genomic interval to protein positions with Ensembl VEP
(hg38, protein coordinates), then take the mean AlphaFold pLDDT of those residues
for the gene's reviewed UniProt entry. Cache both steps so a rerun is cheap.
"""
import json
import os
import urllib.parse
import ssl
import time
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
VEP_CACHE = os.path.join(HERE, "vep_cache.json")
PDB = os.path.join(HERE, "af_pdb")
UPMAP = os.path.join(HERE, "uniprot_map.json")


def post(url, payload, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json",
                         "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=240, context=CTX) as r:
                return json.loads(r.read().decode())
        except Exception:                                  # noqa: BLE001
            time.sleep(6 * (i + 1))
    return None


def get(url, tries=4, timeout=240):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception:                                  # noqa: BLE001
            time.sleep(3 * (i + 1))
    return None


def batch_map(genes):
    q = ("(" + " OR ".join("gene_exact:" + g for g in genes) +
         ") AND organism_id:9606 AND reviewed:true")
    url = ("https://rest.uniprot.org/uniprotkb/search?query=" +
           urllib.parse.quote(q) +
           "&format=json&size=250&fields=accession,gene_names")
    raw = get(url)
    out = {}
    if not raw:
        return out
    try:
        d = json.loads(raw)
    except Exception:                                      # noqa: BLE001
        return out
    for r in d.get("results", []):
        acc = r.get("primaryAccession")
        for gn in r.get("genes", []) or []:
            v = (gn.get("geneName") or {}).get("value")
            if v and v not in out:
                out[v] = acc
    return out





def plddt(acc):
    path = os.path.join(PDB, acc + ".pdb")
    if not os.path.exists(path):
        meta = get("https://alphafold.ebi.ac.uk/api/prediction/" + acc, tries=2)
        if not meta:
            return None
        try:
            j = json.loads(meta)
        except Exception:                                  # noqa: BLE001
            return None
        if not j:
            return None
        raw = get(j[0]["pdbUrl"], tries=2)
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
                pass
    return per or None


def main():
    df = pd.read_excel(os.path.join(HERE, "cannon_variants.xlsx"), header=None)
    body = df.iloc[5:].copy()
    body.columns = [str(c) for c in df.iloc[4].tolist()]
    body = body[body["CHROM"].notna()].reset_index(drop=True)
    print("variants", len(body))

    # gene -> uniprot
    umap = json.load(open(UPMAP)) if os.path.exists(UPMAP) else {}
    genes = sorted({str(g) for g in body["SYMBOL"] if str(g) not in ("nan", "")})
    todo = [g for g in genes if g not in umap]
    for i in range(0, len(todo), 50):
        umap.update(batch_map(todo[i:i + 50]))
        json.dump(umap, open(UPMAP, "w"), indent=1)
        print("  mapped %d/%d" % (min(i + 50, len(todo)), len(todo)), flush=True)
    print("genes mapped", sum(1 for g in genes if umap.get(g)), "/", len(genes))

    # VEP, in batches of 100
    vcache = json.load(open(VEP_CACHE)) if os.path.exists(VEP_CACHE) else {}
    keys = []
    for _, r in body.iterrows():
        k = "%s:%s_%s" % (r["CHROM"], r["start-b38"], r["stop-b38"])
        keys.append(k)

    pending = [(i, k) for i, k in enumerate(keys) if k not in vcache]
    print("VEP pending", len(pending))
    for i in range(0, len(pending), 80):
        chunk = pending[i:i + 80]
        notes = []
        for idx, _ in chunk:
            r = body.iloc[idx]
            chrom = str(r["CHROM"])
            ref, alt = str(r["REF"]), str(r["ALT"])
            if len(ref) > len(alt):            # deletion
                pos = int(r["start-b38"]) + 1
            else:                               # insertion
                pos = int(r["start-b38"])
            notes.append("%s %d . %s %s . . ." % (chrom, pos, ref, alt))
        d = post("https://rest.ensembl.org/vep/human/region?protein=1"
                 "&content-type=application/json", {"variants": notes})
        if not d:
            continue
        for (idx, k), rec in zip(chunk, d):
            best = None
            for tc in (rec.get("transcript_consequences") or []):
                if tc.get("protein_start"):
                    best = tc
                    break
            try:
                if best:
                    ps = int(best["protein_start"])
                    pe = int(best.get("protein_end") or ps)
                    vcache[k] = [ps, pe]
                else:
                    vcache[k] = None
            except Exception:
                vcache[k] = None
        json.dump(vcache, open(VEP_CACHE, "w"))
        print("  vep %d/%d" % (min(i + 80, len(pending)), len(pending)), flush=True)

    # score
    rows = []
    for idx, r in body.iterrows():
        k = keys[idx]
        span = vcache.get(k)
        g = str(r["SYMBOL"])
        acc = umap.get(g)
        if not span or not acc:
            continue
        pl = plddt(acc)
        if not pl:
            continue
        a, b = span
        vals = [pl[p] for p in range(a, b + 1) if p in pl]
        if not vals:
            continue
        rows.append({"gene": g, "start": a, "end": b,
                     "label": 1 if str(r["Pathogenicity category"]).strip() == "P/LP" else 0,
                     "ddd": str(r["DDD subset (n=151)"]).strip().lower() == "yes",
                     "plddt": float(np.mean(vals))})

    json.dump(rows, open(os.path.join(HERE, "cannon_plddt.json"), "w"), indent=1)
    y = np.array([r["label"] for r in rows])
    p = np.array([r["plddt"] for r in rows])
    print("\nscored %d  P/LP %d  B/LB %d" % (len(rows), y.sum(), (y == 0).sum()))


if __name__ == "__main__":
    main()
