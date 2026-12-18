"""Pull benign in-frame indels from the whole ClinVar, not gene by gene.

Earlier gene-by-gene search only surfaced a handful of benign records because
common benign indels are mostly annotated in genes outside our hand-picked list.
Here we query by classification directly and take whatever genes come back.
"""
import json
import os
import re
import ssl
import sys
import time
import urllib.parse
import urllib.request

OUT = os.path.dirname(os.path.abspath(__file__))
E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE


def get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120, context=CTX) as r:
                return r.read().decode("utf-8")
        except Exception:                                      # noqa: BLE001
            time.sleep(3 * (i + 1))
    raise RuntimeError(url[:100])


def esearch(term, retmax, retstart=0):
    q = urllib.parse.urlencode({"db": "clinvar", "retmode": "json",
                                "retmax": retmax, "retstart": retstart,
                                "term": term})
    d = json.loads(get(E + "esearch.fcgi?" + q))
    return d["esearchresult"]["idlist"]


def esummary(ids):
    out = []
    for i in range(0, len(ids), 100):
        q = urllib.parse.urlencode({"db": "clinvar", "retmode": "json",
                                    "id": ",".join(ids[i:i + 100])})
        d = json.loads(get(E + "esummary.fcgi?" + q))
        out.extend(d["result"][k] for k in d["result"]["uids"])
        time.sleep(0.35)
    return out


def parse_positions(pc):
    if not pc or "," in pc:
        return []
    s = pc.strip()
    m = re.search(r"([A-Z][a-z]{2})(\d+)(?:_([A-Z][a-z]{2})(\d+))?(delins|del|ins|dup)", s)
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


def gene_of(rec):
    t = rec.get("title") or ""
    m = re.search(r"\(([A-Z0-9][A-Z0-9\-]{1,14})\):", t)
    return m.group(1) if m else None


def collect(term, want, cap):
    got, start = [], 0
    while len(got) < cap:
        ids = esearch(term, 900, start)
        if not ids:
            break
        for r in esummary(ids):
            lab = label_of(r)
            if lab != want:
                continue
            pc = r.get("protein_change") or ""
            pos = parse_positions(pc)
            if not pos:
                t = r.get("title") or ""
                mk = re.search(r"\(p\.([^)]+)\)", t)
                if mk:
                    pos = parse_positions(mk.group(1))
            if not pos:
                continue
            g = gene_of(r)
            if not g:
                continue
            got.append({"gene": g, "label": lab, "protein_change": pc,
                        "pos_start": pos[0], "pos_end": pos[-1]})
        start += 900
        print("  %s scanned=%d kept=%d" % (want, start, len(got)), file=sys.stderr)
        if start > 6000:
            break
    return got


if __name__ == "__main__":
    base = "(inframe_deletion[All Fields] OR inframe_insertion[All Fields])"
    rows = []
    print("benign:", file=sys.stderr)
    rows += collect(base + ' AND "benign"[germline_classification]', "benign", 4000)
    print("pathogenic:", file=sys.stderr)
    rows += collect(base + ' AND "pathogenic"[germline_classification]', "pathogenic", 4000)
    json.dump(rows, open(os.path.join(OUT, "clinvar_all.json"), "w"), indent=1)
    nb = sum(r["label"] == "benign" for r in rows)
    print("total", len(rows), "benign", nb, "pathogenic", len(rows) - nb)
    from collections import Counter
    print("genes:", Counter(r["gene"] for r in rows).most_common(15))
