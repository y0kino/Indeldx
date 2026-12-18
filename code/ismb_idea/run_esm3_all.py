# -*- coding: utf-8 -*-
"""ESM3 全量 indel 打分（逐变异存分数），增量保存。"""
import sys, os, json, time
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
from esm3_score import score_assay, load
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
PG=r'D:\protein_datasets\proteingym'
mi=pd.read_csv(os.path.join(PG,'DMS_indels.csv'))
OUT='esm3_scores.json'
res=json.load(open(OUT)) if os.path.exists(OUT) else {}
load()
MAXN=650
t0=time.time()
for i,r in enumerate(mi.itertuples()):
    did=r.DMS_id
    if did in res: continue
    fp=os.path.join(PG,'extracted','DMS_ProteinGym_indels',did+'.csv')
    if not os.path.exists(fp): continue
    d=pd.read_csv(fp)
    if len(d)>MAXN: continue
    if r.seq_len>250: continue   # ESM3 长序列太慢，先跳过
    sc=score_assay(r.target_seq,d.mutated_sequence.tolist(),maxlen=1000)
    res[did]=sc
    json.dump(res,open(OUT,'w'))
    sv=np.array([x if x is not None else np.nan for x in sc],float)
    y=d.DMS_score.values; ok=np.isfinite(sv)&np.isfinite(y)
    rho=float(spearmanr(sv[ok],y[ok]).statistic) if ok.sum()>30 else None
    print('[%2d] %-40s n=%4d rho=%s (%.0fs)'%(i+1,did[:40],ok.sum(),
        ('%.3f'%rho) if rho and rho==rho else 'NA',time.time()-t0),flush=True)
print('DONE',round(time.time()-t0,1),'assays',len(res))
