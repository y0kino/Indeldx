"""Parallel VEP resolution for the remaining variants.

The sequential path was bound by per-request latency (about 18 s per batch) rather
than by rate limiting, so several concurrent smaller batches finish far sooner.
Writes the same vep_cache.json the sequential script uses, so the two are
interchangeable and can be resumed.
"""
import json
import os
import ssl
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
CACHE = os.path.join(HERE, "vep_cache.json")
LOCK = threading.Lock()


def post(notes, tries=5):
    payload = {"variants": notes}
    for i in range(tries):
        try:
            req = urllib.request.Request(
                "https://rest.ensembl.org/vep/human/region?protein=1"
                "&content-type=application/json",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json",
                         "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=300, context=CTX) as r:
                return json.loads(r.read().decode())
        except Exception:                                  # noqa: BLE001
            time.sleep(4 * (i + 1))
    return None


def main():
    df = pd.read_excel(os.path.join(HERE, "cannon_variants.xlsx"), header=None)
    body = df.iloc[5:].copy()
    body.columns = [str(c) for c in df.iloc[4].tolist()]
    body = body[body["CHROM"].notna()].reset_index(drop=True)

    keys, notes = [], []
    for _, r in body.iterrows():
        k = "%s:%s_%s" % (r["CHROM"], r["start-b38"], r["stop-b38"])
        chrom, ref, alt = str(r["CHROM"]), str(r["REF"]), str(r["ALT"])
        pos = int(r["start-b38"]) + 1 if len(ref) > len(alt) else int(r["start-b38"])
        keys.append(k)
        notes.append("%s %d . %s %s . . ." % (chrom, pos, ref, alt))

    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [(k, n) for k, n in zip(keys, notes) if k not in cache]
    print("total %d  cached %d  todo %d" % (len(keys), len(cache), len(todo)), flush=True)

    B = 40
    batches = [todo[i:i + B] for i in range(0, len(todo), B)]
    done = [0]

    def work(batch):
        d = post([n for _, n in batch])
        with LOCK:
            if d:
                for (k, _), rec in zip(batch, d):
                    best = None
                    for tc in (rec.get("transcript_consequences") or []):
                        if tc.get("protein_start"):
                            best = tc
                            break
                    try:
                        if best:
                            ps = int(best["protein_start"])
                            pe = int(best.get("protein_end") or ps)
                            cache[k] = [ps, pe]
                        else:
                            cache[k] = None
                    except Exception:                      # noqa: BLE001
                        cache[k] = None
            else:
                for k, _ in batch:
                    cache.setdefault(k, None)
            done[0] += len(batch)
            if done[0] % 200 < B:
                json.dump(cache, open(CACHE, "w"))
                print("  %d/%d" % (done[0], len(todo)), flush=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(work, batches))

    json.dump(cache, open(CACHE, "w"))
    ok = sum(1 for v in cache.values() if v)
    print("resolved %d of %d" % (ok, len(cache)))


if __name__ == "__main__":
    main()
