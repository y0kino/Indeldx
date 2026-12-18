"""Finish downloading AlphaFold models for the Cannon genes, resumable."""
import json
import os
import ssl
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PDB = os.path.join(HERE, "af_pdb")
os.makedirs(PDB, exist_ok=True)
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE


def get(url, tries=3, timeout=300):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception:                                  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def one(acc):
    p = os.path.join(PDB, acc + ".pdb")
    if os.path.exists(p) and os.path.getsize(p) > 10000:
        return 1
    meta = get("https://alphafold.ebi.ac.uk/api/prediction/" + acc)
    if not meta:
        return 0
    try:
        j = json.loads(meta)
    except Exception:                                      # noqa: BLE001
        return 0
    if not j:
        return 0
    raw = get(j[0]["pdbUrl"])
    if not raw:
        return 0
    tmp = p + ".part"
    with open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, p)
    return 1


def main():
    miss = json.load(open(os.path.join(HERE, "missing_acc.json")))
    todo = [a for a in miss
            if not (os.path.exists(os.path.join(PDB, a + ".pdb"))
                    and os.path.getsize(os.path.join(PDB, a + ".pdb")) > 10000)]
    print("missing %d" % len(todo), flush=True)
    ok = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(one, todo)):
            ok += r
            if i % 50 == 0:
                print("  %d/%d ok=%d" % (i, len(todo), ok), flush=True)
    print("done ok=%d of %d" % (ok, len(todo)))


if __name__ == "__main__":
    main()
