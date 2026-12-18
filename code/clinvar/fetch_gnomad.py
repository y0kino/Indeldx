"""gnomAD in-frame indel allele frequencies.

Goal: build a balanced benign set. In-frame indels seen at appreciable allele
frequency in gnomAD are almost certainly tolerated, which is exactly the
"benign" class ClinVar lacks. That gives a large, unbiased comparison group
against ClinVar pathogenic indels.
"""
import json
import ssl
import time
import urllib.request

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
API = "https://gnomad.broadinstitute.org/api"


def gql(query, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(
                API, data=json.dumps({"query": query}).encode(),
                headers={"Content-Type": "application/json",
                         "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120, context=CTX) as r:
                d = json.loads(r.read().decode())
            if "errors" in d and d.get("errors"):
                print("GQL ERR", str(d["errors"])[:200])
            return d
        except Exception as e:                                 # noqa: BLE001
            print("retry", i, str(e)[:80])
            time.sleep(10 * (i + 1))
    return None


QUERY = """
{
  gene(gene_symbol: "%s", reference_genome: GRCh38) {
    gene_id
    symbol
    variants(dataset: gnomad_r4) {
      variant_id
      pos
      consequence
      transcript_consequences { protein_id amino_acids }
      exome { ac an af populations { id ac an } }
      genome { ac an af populations { id ac an } }
    }
  }
}
"""


def fetch(gene):
    d = gql(QUERY % gene)
    if not d or "data" not in d or not d["data"].get("gene"):
        return []
    out = []
    for v in d["data"]["gene"]["variants"]:
        cq = (v.get("consequence") or "").lower()
        if "inframe" not in cq:
            continue
        # protein-level change from the MANE-ish consequence
        aa = None
        for tc in v.get("transcript_consequences") or []:
            if tc.get("amino_acids"):
                aa = tc["amino_acids"]
                break
        ac = 0
        an = 0
        for pop in ("exome", "genome"):
            blk = v.get(pop) or {}
            ac += blk.get("ac") or 0
            an += blk.get("an") or 0
        out.append({"gene": gene, "variant_id": v["variant_id"],
                    "pos": v.get("pos"), "consequence": cq,
                    "amino_acids": aa, "ac": ac, "an": an,
                    "af": (ac / an) if an else 0.0})
    return out


if __name__ == "__main__":
    import sys
    genes = sys.argv[1:]
    allrows = []
    for g in genes:
        rows = fetch(g)
        n_rare = sum(1 for r in rows if 0 < r["af"] < 1e-3)
        print("%-10s inframe=%4d  af<1e-3=%4d" % (g, len(rows), n_rare))
        allrows.extend(rows)
        time.sleep(1.5)
    json.dump(allrows, open("gnomad_indels.json", "w"), indent=1)
    print("total", len(allrows))
