# -*- coding: utf-8 -*-
"""Shared loader replicating E55_light.py conventions exactly (LOO per-assay sign)."""
import json,csv,numpy as np,pandas as pd
from scipy.stats import spearmanr
RD=r"D:/arxiv_llm_db/bio_survey_2026/results"; PG=r"D:/protein_datasets/proteingym"
P=f"{PG}/extracted_scores/zero_shot_indels_scores"
SFE=["plddt_flank","plddt_mean","dcent_mean","burial8","contact12"]
def load():
    meta={x["DMS_id"]:x for x in csv.DictReader(open(f"{PG}/DMS_indels.csv",encoding="utf-8"))}
    D=json.load(open(f"{RD}/E20_feats.json"))
    ids=list(D)
    Y={d:np.array([r["y"] for r in D[d]],float) for d in ids}
    MODS=None;SC={}
    for did in ids:
        rws=[x for x in csv.DictReader(open(f"{P}/{did}.csv",encoding="utf-8")) if x.get("DMS_score")]
        assert len(rws)==len(D[did]),did
        if MODS is None: MODS=[c for c in rws[0] if c not in ("mutated_sequence","DMS_score","DMS_score_bin")]
        SC[did]={m:np.array([float(x[m]) if x.get(m) not in (None,"") else np.nan for x in rws],float) for m in MODS}
    FE={d:{f:np.array([r.get(f,np.nan) for r in D[d]],float) for f in SFE} for d in ids}
    POS={d:np.array([r.get("pos",np.nan) for r in D[d]],float) for d in ids}
    DLEN={d:np.array([r.get("dlen",np.nan) for r in D[d]],float) for d in ids}
    return dict(meta=meta,D=D,ids=ids,Y=Y,MODS=MODS,SC=SC,FE=FE,POS=POS,DLEN=DLEN)

def rk(v):
    v=np.asarray(v,float);k=np.isfinite(v);o=np.full(len(v),np.nan)
    if k.sum()>=5: o[k]=np.argsort(np.argsort(v[k]))/max(1,k.sum()-1)
    return o
def rho(v,y):
    m=np.isfinite(v)&np.isfinite(y)
    if m.sum()<30: return None
    s=spearmanr(v[m],y[m]).statistic; return s if s==s else None

def loo_sign(getter, ids, Y):
    rb={d:rho(getter(d),Y[d]) for d in ids}
    arr=np.array([rb[d] if rb[d] is not None else np.nan for d in ids],float)
    out={}
    for i,d in enumerate(ids):
        o=np.delete(arr,i);o=o[np.isfinite(o)]
        out[d]=1.0 if (len(o) and np.median(o)>=0) else -1.0
    return out

def build(S, sfeats=SFE):
    """returns per-assay rank vectors: model ranks (signed), structure rank, official()"""
    ids=S['ids']; Y=S['Y']; SC=S['SC']; FE=S['FE']; MODS=S['MODS']
    SZ={m:loo_sign(lambda d,m=m:SC[d][m], ids, Y) for m in MODS}
    FS={f:loo_sign(lambda d,f=f:FE[d][f], ids, Y) for f in sfeats}
    RZ={m:{d:np.nan_to_num(rk(SC[d][m]*SZ[m][d])) for d in ids} for m in MODS}
    ST={d:np.nanmean(np.vstack([np.nan_to_num(rk(FE[d][f]*FS[f][d])) for f in sfeats]),axis=0) for d in ids}
    # per-feature signed rank vectors (for structural decomposition)
    FR={f:{d:np.nan_to_num(rk(FE[d][f]*FS[f][d])) for d in ids} for f in sfeats}
    return dict(RZ=RZ,ST=ST,FR=FR,SZ=SZ,FS=FS)

def official(vd, meta):
    """ProteinGym official aggregation: per (UniProt,Selection) mean, then per Selection mean"""
    rows=[dict(UniProt_ID=meta.get(d,{}).get("UniProt_ID"),Selection=meta.get(d,{}).get("coarse_selection_type") or meta.get(d,{}).get("selection_type"),V=x) for d,x in vd.items()]
    df=pd.DataFrame(rows);uf=df.groupby(["UniProt_ID","Selection"]).mean(numeric_only=True)
    return float(uf.groupby("Selection")[["V"]].mean(numeric_only=True)["V"].mean())
