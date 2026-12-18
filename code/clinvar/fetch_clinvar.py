"""Probe: do ClinVar in-frame indels classified pathogenic fall at low-pLDDT positions?

Uses urllib with explicit URL encoding (the shell-level curl path choked on the
brackets and spaces in the ClinVar query string).
"""
import json
import os
import ssl
import re
import sys
import time
import urllib.parse
import urllib.request

OUT = os.path.dirname(os.path.abspath(__file__))
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE


def get(url, tries=4):
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60, context=CTX) as r:
                return r.read().decode("utf-8")
        except Exception as e:          # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError("fetch failed: %s (%s)" % (url[:100], last))


def esearch(term, retmax=800):
    q = urllib.parse.urlencode({"db": "clinvar", "retmode": "json",
                                "retmax": retmax, "term": term})
    d = json.loads(get(EUTILS + "esearch.fcgi?" + q))
    return d["esearchresult"]["idlist"]


def esummary(ids):
    out = []
    for i in range(0, len(ids), 100):
        q = urllib.parse.urlencode({"db": "clinvar", "retmode": "json",
                                    "id": ",".join(ids[i:i + 100])})
        d = json.loads(get(EUTILS + "esummary.fcgi?" + q))
        out.extend(d["result"][k] for k in d["result"]["uids"])
        time.sleep(0.4)
    return out


AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
       "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
       "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
       "Tyr": "Y", "Val": "V", "Ter": "*", "Sec": "U", "Pyl": "O"}


def parse_positions(protein_change):
    """Positions for a single protein change, or [] if it is not a clean single event."""
    if not protein_change:
        return []
    s = protein_change.strip()
    if "," in s:                 # a record carrying several distinct events
        return []
    m = re.search(r"([A-Z][a-z]{2})(\d+)(?:_([A-Z][a-z]{2})(\d+))?"
                  r"(delins|del|ins|dup)", s)
    if m:
        a = int(m.group(2))
        b = int(m.group(4)) if m.group(4) else a
    else:
        m = re.match(r"^([A-Z])(\d+)(?:_([A-Z])(\d+))?(delins|del|ins|dup)", s, re.I)
        if not m:
            return []
        a = int(m.group(2))
        b = int(m.group(4)) if m.group(4) else a
    if b < a:
        a, b = b, a
    if b - a > 60:
        return []
    return list(range(a, b + 1))


def label_of(rec):
    g = rec.get("germline_classification") or {}
    d = (g.get("description") or "").lower()
    if "conflicting" in d:
        return None
    if "pathogenic" in d:
        return "pathogenic"
    if "benign" in d:
        return "benign"
    return None


def main():
    genes = sys.argv[1:] or ["CFTR", "TP53", "BRCA1", "BRCA2", "PTEN", "MLH1",
                             "MSH2", "APC", "NF1", "RB1", "GAA", "IDS", "HEXB",
                             "ASPA", "GLB1", "SERPINA1", "F8", "DMD", "MYBPC3",
                             "LDLR"]
    rows = []
    for g in genes:
        term = ("(inframe_deletion[All Fields] OR inframe_insertion[All Fields])"
                " AND %s[gene]" % g)
        try:
            ids = esearch(term, 800)
        except Exception as e:                                   # noqa: BLE001
            print("SEARCH FAIL", g, str(e)[:120], file=sys.stderr)
            continue
        if not ids:
            print("%-8s ids=  0" % g, file=sys.stderr)
            continue
        kept = 0
        try:
            recs = esummary(ids)
        except Exception as e:                                   # noqa: BLE001
            print("SUMMARY FAIL", g, str(e)[:120], file=sys.stderr)
            continue
        for r in recs:
            lab = label_of(r)
            if not lab:
                continue
            pch = r.get("protein_change") or ""
            pos = parse_positions(pch)
            if not pos:
                title = r.get("title") or ""
                mk = re.search(r"\(p\.([^)]+)\)", title)
                if mk:
                    pos = parse_positions(mk.group(1))
            if not pos:
                continue
            rows.append({"gene": g, "label": lab, "protein_change": pch,
                         "pos_start": pos[0], "pos_end": pos[-1],
                         "title": r.get("title", "")})
            kept += 1
        print("%-8s ids=%3d kept=%3d" % (g, len(ids), kept), file=sys.stderr)

    with open(os.path.join(OUT, "clinvar_indels.json"), "w") as f:
        json.dump(rows, f, indent=1)
    n_p = sum(r["label"] == "pathogenic" for r in rows)
    print("total kept", len(rows), "pathogenic", n_p, "benign", len(rows) - n_p)


if __name__ == "__main__":
    main()
