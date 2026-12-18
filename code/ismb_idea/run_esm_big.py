# -*- coding: utf-8 -*-
"""补 4 套大套：AAV2 采样子集估算 rho，HIS7/KCNJ2 全量。"""
import sys, os, json, time
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\_esm2_pkg')
import numpy as np, pandas as pd, torch, esm
from scipy.stats import spearmanr
torch.cuda.empty_cache()
PG=r'D:\protein_datasets\proteingym'
W=r'E:\vhh_pipeline\shared\05_下载缓存\esm2_t33_650M_UR50D.pt'
mi=pd.read_csv(os.path.join(PG,'DMS_indels.csv'))
OUT='esm2_big.json'
res=json.load(open(OUT)) if os.path.exists(OUT) else {}
m,alpha=esm.pretrained.load_model_and_alphabet_local(W); m.eval().cuda()
stoi=alpha.tok_to_idx; BC=alpha.get_batch_converter()
def run_batch(batch):
    _,_,t=BC([(str(j),s) for j,s in enumerate(batch)]); t=t.cuda()
    with torch.no_grad(): lg=m(t)['logits']
    lp=torch.log_softmax(lg.float(),dim=-1).cpu().numpy(); del lg
    out=[]
    for k,s in enumerate(batch):
        vi=np.array([stoi.get(c,stoi.get('X',0)) for c in s])
        out.append(float(lp[k][1:1+len(s)][np.arange(len(s)),vi].mean()))
    torch.cuda.empty_cache(); return out
def score(wt,seqs,bs=2,maxlen=1000):
    wtsc=float(run_batch([wt])[0])
    sc=[None]*len(seqs); idx=[i for i,s in enumerate(seqs) if len(s)<=maxlen]
    for p in range(0,len(idx),bs):
        ch=[seqs[i] for i in idx[p:p+bs]]
        for i,v in zip(idx[p:p+bs], run_batch(ch)): sc[i]=v-wtsc
    return sc
TARGETS=[('CAPSD_AAV2S_Sinai_2021_library_indels',1200),
         ('CAPSD_AAV2S_Sinai_2021_designed_indels',1200),
         ('HIS7_YEAST_Pokusaeva_2019_indels',None),
         ('KCNJ2_MOUSE_Macdonald_2022_indels',None)]
t0=time.time()
for did,cap in TARGETS:
    if did in res: print('skip',did); continue
    r=mi[mi.DMS_id==did].iloc[0]
    d=pd.read_csv(os.path.join(PG,'extracted','DMS_ProteinGym_indels',did+'.csv'))
    sub=d.sample(n=min(cap,len(d)),random_state=0) if cap else d
    sc=score(r.target_seq, sub.mutated_sequence.tolist(), bs=2)
    y=sub.DMS_score.values
    ok=np.array([x is not None for x in sc])&np.isfinite(y)
    sv=np.array([x if x is not None else np.nan for x in sc],float)
    rho=float(spearmanr(sv[ok],y[ok]).statistic) if ok.sum()>30 else None
    res[did]=dict(rho=rho,n=int(ok.sum()),n_total=int(len(d)),sampled=bool(cap))
    json.dump(res,open(OUT,'w'),indent=2)
    print('%-44s n=%5d rho=%.3f (%.0fs)'%(did[:44],ok.sum(),rho if rho else -9,time.time()-t0),flush=True)
print('BIG DONE',round(time.time()-t0,1))
