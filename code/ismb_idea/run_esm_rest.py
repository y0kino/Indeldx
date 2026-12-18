import sys, os, json, time
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea')
sys.path.insert(0, r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\_esm2_pkg')
exec(open(r'D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\run_esm_fast.py').read().split('t0=time.time()')[0])
import pandas as pd, numpy as np
t0=time.time()
# 跳过超大套（>5000 条），最后单独采样
BIG={'CAPSD_AAV2S_Sinai_2021_designed_indels','CAPSD_AAV2S_Sinai_2021_library_indels',
     'KCNJ2_MOUSE_Macdonald_2022_indels','HIS7_YEAST_Pokusaeva_2019_indels'}
for i,r in enumerate(mi.itertuples()):
    did=r.DMS_id
    if did in res and res[did].get('rho') is not None: continue
    if did in BIG: continue
    fp=os.path.join(PG,'extracted','DMS_ProteinGym_indels',did+'.csv')
    if not os.path.exists(fp): continue
    d=pd.read_csv(fp)
    sc=score_assay(r.target_seq,d.mutated_sequence.tolist(),bs=64,maxlen=1000)
    y=d.DMS_score.values; ok=np.isfinite(sc)&np.isfinite(y)
    rho=float(spearmanr(sc[ok],y[ok]).statistic) if ok.sum()>30 else None
    res[did]=dict(rho=rho,n=int(ok.sum()),n_total=int(len(d)))
    json.dump(res,open(OUT,'w'),indent=2)
    print('[%2d] %-44s n=%5d rho=%s (%.0fs)'%(i+1,did[:44],ok.sum(),('%.3f'%rho) if rho and rho==rho else 'NA',time.time()-t0),flush=True)
print('REST DONE',round(time.time()-t0,1))
