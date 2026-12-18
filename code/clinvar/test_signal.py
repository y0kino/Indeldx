"""Step 2: pull AlphaFold pLDDT per gene and test whether pathogenic in-frame
indels sit at lower-confidence positions than benign ones.
"""
import json
import os
import ssl
import time
import urllib.request

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

GENE2UNIPROT = {
    "CFTR": "P13569", "TP53": "P04637", "BRCA1": "P38398", "BRCA2": "P51587",
    "PTEN": "P60484", "MLH1": "P40692", "MSH2": "P43246", "APC": "P25054",
    "NF1": "P21359", "RB1": "P06400", "GAA": "P10253", "IDS": "P22304",
    "HEXB": "P07686", "ASPA": "P45381", "GLB1": "P16278",
    "SERPINA1": "P01009", "F8": "P00451", "MYBPC3": "Q14896",
    "LDLR": "P01130", "SCN1A": "P35498", "KCNQ1": "P51787",
    "MYH7": "P12883", "TTN": "Q8WZ42", "OTC": "P00480", "PAH": "P00439",
    "GLA": "P06280", "HEXA": "P06865", "NPC1": "O15118", "GBA": "P04062",
    "COL1A1": "P02452", "COL1A2": "P08123", "FBN1": "P35555",
}


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90, context=CTX) as r:
                return r.read()
        except Exception:                                     # noqa: BLE001
            time.sleep(2 * (i + 1))
    raise RuntimeError("fetch failed " + url)


def plddt_for(uniprot):
    """Mean pLDDT per residue from the AlphaFold model confidence file (B-factor)."""
    meta = json.loads(get("https://alphafold.ebi.ac.uk/api/prediction/" + uniprot))
    if not meta:
        return None
    url = meta[0]["pdbUrl"]
    txt = get(url).decode("utf-8", "replace")
    per = {}
    for line in txt.splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        resseq = int(line[22:26])
        b = float(line[60:66])
        per.setdefault(resseq, b)
    return per


def main():
    rows = json.load(open(os.path.join(OUT, "clinvar_indels.json")))
    by_gene = {}
    for r in rows:
        by_gene.setdefault(r["gene"], []).append(r)

    table = []
    for gene, recs in by_gene.items():
        up = GENE2UNIPROT.get(gene)
        if not up:
            print("no uniprot for", gene)
            continue
        try:
            pl = plddt_for(up)
        except Exception as e:                                # noqa: BLE001
            print("plddt fail", gene, str(e)[:80])
            continue
        if not pl:
            print("empty plddt", gene)
            continue
        n_used = 0
        for r in recs:
            vals = [pl[p] for p in range(r["pos_start"], r["pos_end"] + 1) if p in pl]
            if not vals:
                continue
            r["plddt"] = float(np.mean(vals))
            n_used += 1
        print("%-6s len=%5d  used=%3d" % (gene, len(pl), n_used))
        table.extend(r for r in recs if "plddt" in r)

    json.dump(table, open(os.path.join(OUT, "clinvar_plddt.json"), "w"), indent=1)

    pat = np.array([r["plddt"] for r in table if r["label"] == "pathogenic"])
    ben = np.array([r["plddt"] for r in table if r["label"] == "benign"])
    print("\nn_pathogenic=%d  mean pLDDT=%.2f  median=%.2f" % (len(pat), pat.mean(), np.median(pat)))
    print("n_benign=%d      mean pLDDT=%.2f  median=%.2f" % (len(ben), ben.mean(), np.median(ben)))
    if len(ben) > 2:
        from scipy import stats
        u = stats.mannwhitneyu(pat, ben, alternative="less")
        print("Mann-Whitney (pathogenic lower): U=%.1f p=%.4g" % (u.statistic, u.pvalue))
        pooled = np.concatenate([pat, ben])
        print("difference in mean pLDDT = %.2f (pooled SD %.2f, effect %.2f SD)" %
              (ben.mean() - pat.mean(), pooled.std(),
               (ben.mean() - pat.mean()) / pooled.std()))


if __name__ == "__main__":
    main()
