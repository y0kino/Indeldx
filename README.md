# IndelDx reproducibility package

Code, derived tables and figures for the ISMB/ECCB 2027 submission.

Directory layout
- paper/                 the LaTeX source (ismb2027_indeldx_en.tex), refs.bib, the OUP class and the compiled PDF
- paper/Fig/             all figure PDFs used by the paper
- paper/make_figs.py     script that draws figures 2-5 and the supplementary-style figures
- code/ismb_idea/        core analysis: tolerance decomposition, structural features, IndelDx benchmark
- code/clinvar/          clinical validation: ClinVar in-frame indels, DDD comparison, figures for Table/Fig 3
- data/structures/       the seven AlphaFold structures used in the paper's structural figures

How to run

Environment: Python 3.11, pandas 2.2.3, numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.
On this machine: D:\conda_envs\flashhead\python.exe

Main benchmark results (about 2 minutes):

    D:\conda_envs\flashhead\python.exe code\ismb_idea\final5.py

Expected: PoET 0.5169, 24-model ensemble 0.5230, ensemble+structural site part 0.5560,
zero-shot site field 0.5601.

Inference statistics with bootstrap (about 6 minutes):

    D:\conda_envs\flashhead\python.exe code\ismb_idea\final4.py

Clinical validation (ClinVar, Table 2 / Section 4.3):

    D:\conda_envs\flashhead\python.exe code\clinvar\fetch_all.py        # collect ClinVar in-frame indels
    D:\conda_envs\flashhead\python.exe code\clinvar\attach_batch.py      # map genes to UniProt and attach AlphaFold pLDDT
    D:\conda_envs\flashhead\python.exe code\clinvar\final_analysis.py    # AUROC, within-gene test, bins

DDD comparison (Figure 3):

    D:\conda_envs\flashhead\python.exe code\clinvar\score_cannon.py      # score the Cannon benchmark variants
    D:\conda_envs\flashhead\python.exe code\clinvar\final_compare.py     # AUROC against the nine tools
    D:\conda_envs\flashhead\python.exe code\clinvar\fivefeat.py          # five structural features check

Figures:

    D:\conda_envs\flashhead\python.exe paper\make_figs.py

Notes

- The scripts in code/ismb_idea and code/clinvar contain absolute paths from the original
  working machine (D:\arxiv_llm_db\bio_survey_2026\... and D:\protein_datasets\proteingym\...).
  If you run elsewhere, replace those roots; data file names are unchanged.
- code/clinvar/ relies on the AlphaFold PDB cache; it is not shipped to keep this package
  small. Re-running attach_batch.py downloads what is missing from alphafold.ebi.ac.uk.
- Data sources: ProteinGym DMS_indels (https://zenodo.org/record/15293562), ClinVar,
  AlphaFold DB, and Cannon et al. BMC Med Genomics 2023 supplementary table.
- Reproducing the paper PDF: from paper/, run pdflatex, bibtex, pdflatex twice.
