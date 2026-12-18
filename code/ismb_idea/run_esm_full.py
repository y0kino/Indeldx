# -*- coding: utf-8 -*-
"""Full ESM2 indel scoring over all 66 assays -> official protocol score."""
import sys, os, json, time
sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
sys.path.insert(0,r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\_esm2_pkg')
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from esm_score import batched_logits, load_esm2

PG=r'D:\protein_datasets\proteingym'
mi=pd.read_csv(os.path.join(PG,'DMS_indels.csv'))
m,alpha=load_esm2()
stoi=alpha.tok_to_idx
def logp_matrix(seqs, bs=8, maxlen=1022):
    return batched_logits(seqs, bs=bs, maxlen=maxlen)

out={}
t0=time.time()
for i,r in enumerate(mi.itertuples()):
    did=r.DMS_id; wt=r.target_seq
    fp=os.path.join(PG,'extracted','DMS_ProteinGym_indels',did+'.csv')
    if not os.path.exists(fp): continue
    d=pd.read_csv(fp)
    seqs=d.mutated_sequence.tolist()
    # WT baseline
    wt_lp=logp_matrix([wt],bs=1)[0]
    if wt_lp is None: 
        print('skip wt long',did); continue
    widx=np.array([stoi.get(c,stoi.get('X',0)) for c in wt])
    wt_sc=wt_lp[1:1+len(wt)][np.arange(len(wt)),widx].mean()
    lps=logp_matrix(seqs,bs=8,maxlen=1022)
    sc=np.full(len(seqs),np.nan)
    for k,(s,lp) in enumerate(zip(seqs,lps)):
        if lp is None or len(s)>1022: continue
        vidx=np.array([stoi.get(c,stoi.get('X',0)) for c in s])
        sc[k]=lp[1:1+len(s)][np.arange(len(s)),vidx].mean()-wt_sc
    y=d.DMS_score.values
    ok=np.isfinite(sc)&np.isfinite(y)
    rho=spearmanr(sc[ok],y[ok]).statistic if ok.sum()>30 else np.nan
    out[did]=dict(rho=float(rho) if rho==rho else None,n=int(ok.sum()),n_total=len(d))
    print('[%2d/%d] %-45s n=%5d rho=%.3f  (%.0fs)'%(i+1,len(mi),did[:45],ok.sum(),rho if rho==rho else -9,time.time()-t0),flush=True)
json.dump(out,open('esm2_indel_scores.json','w'),indent=2)
print('DONE',time.time()-t0)
