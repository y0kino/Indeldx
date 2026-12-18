# -*- coding: utf-8 -*-
"""重跑 ESM2 并存逐变异分数（供融合用）。增量保存，可断点续跑。"""
import sys, os, json, time
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\_esm2_pkg')
import numpy as np, pandas as pd, torch, esm
from scipy.stats import spearmanr
torch.cuda.empty_cache()
DEV='cuda'; PG=r'D:\protein_datasets\proteingym'
W=r'E:\vhh_pipeline\shared\05_下载缓存\esm2_t33_650M_UR50D.pt'
mi=pd.read_csv(os.path.join(PG,'DMS_indels.csv'))
OUT='esm2_scores_full.json'
res=json.load(open(OUT)) if os.path.exists(OUT) else {}
m,alpha=esm.pretrained.load_model_and_alphabet_local(W); m.eval().to(DEV)
stoi=alpha.tok_to_idx; BC=alpha.get_batch_converter()
def run_batch(batch):
    _,_,t=BC([(str(j),s) for j,s in enumerate(batch)]); t=t.to(DEV)
    with torch.no_grad(): lg=m(t)['logits']
    lp=torch.log_softmax(lg.float(),dim=-1).cpu().numpy()
    del lg
    out=[]
    for k,s in enumerate(batch):
        vi=np.array([stoi.get(c,stoi.get('X',0)) for c in s])
        out.append(lp[k][1:1+len(s)][np.arange(len(s)),vi].mean())
    torch.cuda.empty_cache(); return out
def score_assay(wt,seqs,bs=2,maxlen=1000):
    if len(wt)>maxlen: return [None]*len(seqs)
    wtsc=float(run_batch([wt])[0])
    sc=[None]*len(seqs)
    idx=[i for i,s in enumerate(seqs) if len(s)<=maxlen]
    for p in range(0,len(idx),bs):
        ch=[seqs[i] for i in idx[p:p+bs]]
        vals=run_batch(ch)
        for i,v in zip(idx[p:p+bs],vals): sc[i]=float(v-wtsc)
    return sc
MAXN=650
t0=time.time()
for i,r in enumerate(mi.itertuples()):
    did=r.DMS_id
    if did in res: continue
    fp=os.path.join(PG,'extracted','DMS_ProteinGym_indels',did+'.csv')
    if not os.path.exists(fp): continue
    d=pd.read_csv(fp)
    if len(d)>MAXN: continue
    sc=score_assay(r.target_seq,d.mutated_sequence.tolist(),bs=2)
    res[did]=sc
    json.dump(res,open(OUT,'w'))
    n=sum(1 for x in sc if x is not None)
    print('[%2d] %-42s n=%4d (%.0fs)'%(i+1,did[:42],n,time.time()-t0),flush=True)
print('DONE',round(time.time()-t0,1),'| assays',len(res))
