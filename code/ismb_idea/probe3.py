import pandas as pd, numpy as np, json, os, warnings
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings('ignore')
F=json.load(open(r'D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json'))
mi=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_indels.csv')
ms=pd.read_csv(r'D:\protein_datasets\proteingym\DMS_substitutions.csv')
print('=== indel vs substitution protein overlap ===')
ui=set(mi.UniProt_ID); us=set(ms.UniProt_ID)
ov=ui&us
print('indel uniprot',len(ui),'subs uniprot',len(us),'overlap',len(ov))
print(sorted(ov))
print()
print('indel assays on overlapping proteins:')
print(mi[mi.UniProt_ID.isin(ov)][['DMS_id','UniProt_ID','selection_type','DMS_total_number_mutants']].to_string())
print()
print('subs assays on overlapping proteins:')
print(ms[ms.UniProt_ID.isin(ov)][['DMS_id','UniProt_ID','selection_type','DMS_total_number_mutants']].head(20).to_string())
