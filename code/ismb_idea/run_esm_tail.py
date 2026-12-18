import sys, os, json, time
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\_esm2_pkg')
import numpy as np, pandas as pd, torch, esm
from scipy.stats import spearmanr
DEV='cuda'; PG=r'D:\protein_datasets\proteingym'
W=r'E:\vhh_pipeline\shared\05_下载缓存\esm2_t33_650M_UR50D.pt'
mi=pd.read_csv(os.path.join(PG,'DMS_indels.csv')); OUT='esm2_indel_scores.json'
res=json.load(open(OUT)) if os.path.exists(OUT) else {}
m,alpha=esm.pretrained.load_model_and_alphabet_local(W); m.eval().to(DEV)
stoi=alpha.tok_to_idx; BC=alpha.get_batch_converter()
def dyn_bs(L):
    # keep tokens*batch ~ 20000 to stay under VRAM
    return max(1, min(32, int(8000/max(L,1))))
def run_batch(batch):
    _,_,t=BC([(str(j),s) for j,s in enumerate(batch)]); t=t.to(DEV)
    with torch.no_grad(): lg=m(t)['logits']
    lp=torch.log_softmax(lg.float(),dim=-1).cpu().numpy()
    out=[]
    for k,s in enumerate(batch):
        vi=np.array([stoi.get(c,stoi.get('X',0)) for c in s])
        out.append(lp[k][1:1+len(s)][np.arange(len(s)),vi].mean())
    return out
def score_assay(wt,seqs,maxlen=1000):
    if len(wt)>maxlen: return np.full(len(seqs),np.nan)
    wtsc=run_batch([wt])[0]
    sc=np.full(len(seqs),np.nan)
    idx=[i for i,s in enumerate(seqs) if len(s)<=maxlen]
    p=0
    while p<len(idx):
        L=len(seqs[idx[p]]); bs=dyn_bs(L)
        chunk=[seqs[i] for i in idx[p:p+bs]]
        try:
            vals=run_batch(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); bs=max(1,bs//2)
            chunk=[seqs[i] for i in idx[p:p+bs]]; vals=run_batch(chunk)
        for i,v in zip(idx[p:p+bs],vals): sc[i]=v-wtsc
        p+=bs
    return sc
t0=time.time()
SKIP={'CAPSD_AAV2S_Sinai_2021_designed_indels','CAPSD_AAV2S_Sinai_2021_library_indels',
      'HIS7_YEAST_Pokusaeva_2019_indels','KCNJ2_MOUSE_Macdonald_2022_indels'}
MAXN=600  # 只跑小套，大套最后单独采样
for i,r in enumerate(mi.itertuples()):
    did=r.DMS_id
    if did in res and res[did].get('rho') is not None: continue
    if did in SKIP: continue
    _t=pd.read_csv(os.path.join(PG,'extracted','DMS_ProteinGym_indels',did+'.csv'))
    if len(_t)>MAXN: continue
    fp=os.path.join(PG,'extracted','DMS_ProteinGym_indels',did+'.csv')
    if not os.path.exists(fp): continue
    d=pd.read_csv(fp)
    sc=score_assay(r.target_seq,d.mutated_sequence.tolist())
    y=d.DMS_score.values; ok=np.isfinite(sc)&np.isfinite(y)
    rho=float(spearmanr(sc[ok],y[ok]).statistic) if ok.sum()>30 else None
    res[did]=dict(rho=rho,n=int(ok.sum()),n_total=int(len(d)))
    json.dump(res,open(OUT,'w'),indent=2)
    print('[%2d] %-44s L=%d n=%5d rho=%s (%.0fs)'%(i+1,did[:44],r.seq_len,ok.sum(),
        ('%.3f'%rho) if rho and rho==rho else 'NA',time.time()-t0),flush=True)
print('TAIL DONE',round(time.time()-t0,1))
