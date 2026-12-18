# -*- coding: utf-8 -*-
"""ESM2 zero-shot scoring for IN-DEL variants (masked marginal + length norm).
For each mutated sequence, score = mean over mutated positions of logP(observed | mask),
minus the wild-type baseline at the corresponding alignment, then length-normalize.
"""
import sys, os
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\_esm2_pkg')
import torch, esm, numpy as np, pandas as pd

W = r'E:\vhh_pipeline\shared\05_下载缓存\esm2_t33_650M_UR50D.pt'
_DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
_MODEL = None; _ALPHA = None
def load_esm2():
    global _MODEL, _ALPHA
    if _MODEL is None:
        m, a = esm.pretrained.load_model_and_alphabet_local(W)
        m.eval()
        if _DEV == 'cuda': m = m.cuda()
        _MODEL, _ALPHA = m, a
    return _MODEL, _ALPHA

def batched_logits(seqs, bs=8, maxlen=1024):
    """return list of (logprobs [L,33]) for each seq, no grad"""
    m, alpha = load_esm2()
    tok = alpha.get_batch_converter()
    out = []
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i+bs]
        # skip overly long ones (memory)
        keep = [s for s in chunk if len(s) <= maxlen]
        if not keep:
            out.extend([None]*len(chunk)); continue
        data = [(str(j), s) for j, s in enumerate(keep)]
        _, _, toks = tok(data)
        if _DEV == 'cuda': toks = toks.cuda()
        with torch.no_grad():
            lg = m(toks)['logits']           # [B,L,33]
        lp = torch.log_softmax(lg.float(), dim=-1).cpu().numpy()
        k = 0
        for s in chunk:
            if len(s) <= maxlen:
                out.append(lp[k][:len(s)+2])   # bos + residues + eos
                k += 1
            else:
                out.append(None)
    return out

def score_variants(wt, variants, bs=8):
    """variants: list of mutated sequences.
       score = mean_logP(mutated positions in variant) - mean_logP(wt at aligned positions)
       length-normalized. Higher = more likely = fitter."""
    m, alpha = load_esm2()
    # alphabet index map
    stoi = alpha.tok_to_idx
    def one(seq):
        lp = batched_logits([seq], bs=1)[0]
        if lp is None: return np.nan
        return lp
    # WT logprobs once
    wt_lp = one(wt)
    if wt_lp is None: return np.full(len(variants), np.nan)
    wt_idx = np.array([stoi[c] for c in wt])
    wt_sc = wt_lp[1:1+len(wt)][np.arange(len(wt)), wt_idx]   # logP(wt residue at each pos)
    res = []
    for v in variants:
        if len(v) > 1022: res.append(np.nan); continue
        lp = one(v)
        if lp is None: res.append(np.nan); continue
        vidx = np.array([stoi.get(c, stoi.get('X', 0)) for c in v])
        sc = lp[1:1+len(v)][np.arange(len(v)), vidx]
        n = len(v)
        # length-normalized: mean logP of variant minus mean logP of WT
        res.append(float(sc.mean() - wt_sc.mean()))
    return np.array(res)
