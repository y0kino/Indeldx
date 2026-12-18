# -*- coding: utf-8 -*-
"""ESM3 zero-shot indel scoring (sequence log-likelihood, length-normalized)."""
import sys, os, json, time
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
import esm3_stub, torch, numpy as np
from esm.models.esm3 import ESM3
from esm.tokenization import TokenizerCollection, EsmSequenceTokenizer
from esm.sdk.api import ESMProtein, LogitsConfig

W = r'E:\teacherstudnet model\esm3_sm_open_v1.pth'
_M = None
def load():
    global _M
    if _M is None:
        tc = TokenizerCollection(sequence=EsmSequenceTokenizer(), structure=None,
            secondary_structure=None, sasa=None, function=None, residue_annotations=None)
        def ef(dev): raise RuntimeError('structure not needed')
        with torch.device('cuda'):
            m = ESM3(d_model=1536, n_heads=24, v_heads=256, n_layers=48,
                     structure_encoder_fn=ef, structure_decoder_fn=ef,
                     function_decoder_fn=ef, tokenizers=tc).eval()
        m.load_state_dict(torch.load(W, map_location='cuda', weights_only=False))
        _M = m
    return _M

def mean_logp(m, seq, maxlen=1000):
    """mean logP of observed residues, forward pass on the whole sequence."""
    if len(seq) > maxlen or len(seq) == 0: return None
    p = ESMProtein(sequence=seq)
    t = m.encode(p)
    with torch.no_grad():
        out = m.logits(t, LogitsConfig(sequence=True))
    lg = out.logits.sequence          # [1, L+2, vocab]
    lp = torch.log_softmax(lg.float(), dim=-1)[0]
    ids = t.sequence                   # 1-D token ids [L+2]
    L = len(seq)
    vals = lp[torch.arange(1, L+1, device=lp.device), ids[1:L+1].long()]
    return float(vals.mean().item())

def score_assay(wt, seqs, maxlen=1000):
    m = load()
    base = mean_logp(m, wt, maxlen)
    if base is None: return [None]*len(seqs)
    out = []
    for s in seqs:
        v = mean_logp(m, s, maxlen)
        out.append(None if v is None else v - base)
    return out
