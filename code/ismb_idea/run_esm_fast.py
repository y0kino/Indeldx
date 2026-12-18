# -*- coding: utf-8 -*-
"""Fast ESM2 indel scoring: true batching, incremental save, resume-safe."""
import sys, os, json, time
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\_esm2_pkg')
import numpy as np, pandas as pd, torch, esm
from scipy.stats import spearmanr

DEV='cuda' if torch.cuda.is_available() else 'cpu'
PG=r'D:\protein_datasets\proteingym'
W=r'E:\vhh_pipeline\shared\05_下载缓存\esm2_t33_650M_UR50D.pt'
mi=pd.read_csv(os.path.join(PG,'DMS_indels.csv'))
OUT='esm2_indel_scores.json'
res=json.load(open(OUT)) if os.path.exists(OUT) else {}

m,alpha=esm.pretrained.load_model_and_alphabet_local(W); m.eval(); m=m.to(DEV)
stoi=alpha.tok_to_idx
BC=alpha.get_batch_converter()

def score_assay(wt, seqs, bs=64, maxlen=1000):
    """mean logP(variant) - mean logP(WT), batched."""
    def run_batch(batch):
        data=[(str(j),s) for j,s in enumerate(batch)]
        _,_,toks=BC(data); toks=toks.to(DEV)
        with torch.no_grad():
            lg=m(toks)['logits']
        lp=torch.log_softmax(lg.float(),dim=-1).cpu().numpy()
        out=[]
        for k,s in enumerate(batch):
            vi=np.array([stoi.get(c,stoi.get('X',0)) for c in s])
            out.append(lp[k][1:1+len(s)][np.arange(len(s)),vi].mean())
        return out
    # WT
    if len(wt)>maxlen: return np.full(len(seqs),np.nan)
    wtsc=run_batch([wt])[0]
    sc=np.full(len(seqs),np.nan)
    idx=[i for i,s in enumerate(seqs) if len(s)<=maxlen]
    for b in range(0,len(idx),bs):
        chunk=[seqs[i] for i in idx[b:b+bs]]
        vals=run_batch(chunk)
        for i,v in zip(idx[b:b+bs],vals): sc[i]=v-wtsc
    return sc

t0=time.time()
for i,r in enumerate(mi.itertuples()):
    did=r.DMS_id
    if did in res and res[did].get('rho') is not None: 
        print('[%2d] skip(done) %s'%(i+1,did[:40]),flush=True); continue
    fp=os.path.join(PG,'extracted','DMS_ProteinGym_indels',did+'.csv')
    if not os.path.exists(fp): continue
    d=pd.read_csv(fp)
    sc=score_assay(r.target_seq, d.mutated_sequence.tolist(), bs=64, maxlen=1000)
    y=d.DMS_score.values; ok=np.isfinite(sc)&np.isfinite(y)
    rho=float(spearmanr(sc[ok],y[ok]).statistic) if ok.sum()>30 else None
    res[did]=dict(rho=rho, n=int(ok.sum()), n_total=int(len(d)))
    json.dump(res,open(OUT,'w'),indent=2)
    print('[%2d/%d] %-44s n=%5d rho=%s  (%.0fs)'%(i+1,len(mi),did[:44],ok.sum(),
          ('%.3f'%rho) if rho==rho and rho is not None else 'NA',time.time()-t0),flush=True)
print('DONE',round(time.time()-t0,1),'s')
