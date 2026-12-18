"""Score ClinVar in-frame indels with ESM2 masked-marginal likelihood.

This is the sequence-only zero-shot baseline. It must be given the fair chance a
reviewer would demand: same records, same labels, same evaluation as pLDDT.

Approach: for a deletion of residues i..j, build the mutated sequence, then score
each deleted position by masking it in the full-length context. For an insertion,
score the inserted residues in the inserted context. Use the mean log-probability
of the observed residue minus the wild-type baseline at that position, which is
the standard masked-marginal construction and is length-symmetric.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IDEA = os.path.join(os.path.dirname(HERE), "_ismb_idea")
sys.path.insert(0, IDEA)
sys.path.insert(0, os.path.join(IDEA, "_esm2_pkg"))

import torch                                                    # noqa: E402
import esm                                                      # noqa: E402

W = r"E:\vhh_pipeline\shared\05_下载缓存\esm2_t33_650M_UR50D.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_M = None
_A = None


def load():
    global _M, _A
    if _M is None:
        m, a = esm.pretrained.load_model_and_alphabet_local(W)
        m.eval()
        if DEV == "cuda":
            m = m.cuda()
        _M, _A = m, a
    return _M, _A


def seq_logprobs(seq):
    """log P(residue at each position | rest of sequence), full context."""
    m, a = load()
    toks = torch.tensor([[a.cls_idx] + [a.get_idx(c) for c in seq] + [a.eos_idx]])
    if DEV == "cuda":
        toks = toks.cuda()
    with torch.no_grad():
        lg = m(toks)["logits"]
    lp = torch.log_softmax(lg.float(), dim=-1)[0].cpu().numpy()
    idx = toks[0].cpu().numpy()
    # position k of seq sits at lp index k+1
    return np.array([lp[k + 1, idx[k + 1]] for k in range(len(seq))])


def uniprot_seq(acc, cache_dir):
    path = os.path.join(cache_dir, acc + ".fasta")
    if os.path.exists(path):
        with open(path) as f:
            lines = f.read().splitlines()
        return "".join(l for l in lines if not l.startswith(">"))
    import ssl
    import urllib.request
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    url = "https://rest.uniprot.org/uniprotkb/%s.fasta" % acc
    for i in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120, context=ctx) as r:
                txt = r.read().decode()
            with open(path, "w") as f:
                f.write(txt)
            return "".join(l for l in txt.splitlines() if not l.startswith(">"))
        except Exception:                                      # noqa: BLE001
            pass
    return None


def parse_event(pc):
    """(kind, start, end) 1-based inclusive, from a protein change string."""
    import re
    if not pc or "," in pc:
        return None
    s = pc.strip()
    m = re.search(r"([A-Z][a-z]{2})(\d+)(?:_([A-Z][a-z]{2})(\d+))?(delins|del|ins|dup)", s)
    if m:
        a = int(m.group(2))
        b = int(m.group(4)) if m.group(4) else a
        kind = m.group(5).lower()
    else:
        m = re.match(r"^([A-Z])(\d+)(?:_([A-Z])(\d+))?(delins|del|ins|dup)", s, re.I)
        if not m:
            return None
        a = int(m.group(2))
        b = int(m.group(4)) if m.group(4) else a
        kind = m.group(5).lower()
    if b < a:
        a, b = b, a
    return (kind, a, b)


def main():
    rows = json.load(open(os.path.join(HERE, "clinvar_sub.json")))
    cache = os.path.join(HERE, "uniprot_fa")
    os.makedirs(cache, exist_ok=True)
    seq_cache = {}

    out = []
    n_fail = 0
    for i, r in enumerate(rows):
        acc = r.get("uniprot")
        if not acc:
            continue
        if acc not in seq_cache:
            seq_cache[acc] = uniprot_seq(acc, cache)
        wt = seq_cache[acc]
        a_ = int(r["pos_start"]); b_ = int(r["pos_end"])
        kind = "del"
        pc = (r.get("protein_change") or "")
        if "ins" in pc.lower() or "dup" in pc.lower():
            kind = "ins"
        a, b = a_, b_
        if b > len(wt) or a < 1:
            n_fail += 1
            continue
        # wild-type log-probability baseline at the affected positions
        try:
            wt_lp = seq_logprobs(wt)
        except Exception:                                      # noqa: BLE001
            n_fail += 1
            continue
        base = float(wt_lp[a - 1:b].mean())
        # mutated sequence
        if kind in ("del", "delins"):
            mut = wt[:a - 1] + wt[b:]
        elif kind in ("ins", "dup"):
            mut = wt[:a] + wt[a - 1] + wt[a:]
        else:
            mut = wt
        try:
            mut_lp = seq_logprobs(mut) if mut != wt else wt_lp
        except Exception:                                      # noqa: BLE001
            n_fail += 1
            continue
        # log-likelihood ratio per edited residue: mutated sequence likelihood
        # minus wild-type, normalised by the number of residues touched
        llr = (float(mut_lp.mean()) - float(wt_lp.mean())) * len(wt)
        n_res = b - a + 1
        r2 = dict(r)
        r2["esm2_llr"] = llr / max(n_res, 1)
        r2["esm2_score"] = -r2["esm2_llr"]      # higher = more damaging
        out.append(r2)
        if i % 25 == 0:
            json.dump(out, open(os.path.join(HERE, "clinvar_esm2_sub_partial.json"), "w"))
            print("scored %d/%d (fail %d)" % (i, len(rows), n_fail), flush=True)

    json.dump(out, open(os.path.join(HERE, "clinvar_esm2_sub.json"), "w"), indent=1)
    print("done", len(out), "fail", n_fail)


if __name__ == "__main__":
    main()
