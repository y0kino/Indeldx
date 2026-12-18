# -*- coding: utf-8 -*-
"""SEAM GEOMETRY: the edit-specific structural signal nobody uses.
For a deletion of residue i: the peptide must close the gap between i-1 and i+1.
   strain = d_Ca(i-1, i+1)  (normal consecutive Ca-Ca = 3.8 A; >6 A = hard to close)
For an insertion at i (between i and i+1): the existing gap d_Ca(i,i+1) must
   accommodate one more residue -> extra slack needed.
Also: peptide-plane / secondary-structure context at the seam."""
import numpy as np, os, json, csv, glob

PDB=r"D:\protein_datasets\proteingym\extracted_structures\ProteinGym_AF2_structures"
def read_ca(pdb):
    """return (seq_by_resnum dict, ca coords dict)"""
    ca={}; seq={}; bfac={}
    with open(pdb) as f:
        for line in f:
            if not line.startswith("ATOM"): continue
            name=line[12:16].strip(); res=line[17:20].strip()
            chain=line[21]; resi=int(line[22:26]); 
            x=float(line[30:38]); y=float(line[38:46]); z=float(line[46:54])
            b=float(line[60:66])
            three2one={'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
                'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
                'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V','UNK':'X'}
            if name=='CA':
                ca[resi]=np.array([x,y,z]); seq[resi]=three2one.get(res,'X'); bfac[resi]=b
    return ca,seq,bfac

def seam_features(ca,seq,bfac,pos,kind):
    """pos: 0-based index in the WT sequence of the affected residue
       kind: 'del' (remove residue at pos) or 'ins' (insert before pos+1 / after pos)"""
    keys=sorted(ca)
    if not keys: return None
    # need mapping seq index -> resnum: assume contiguous numbering from keys[0]
    base=keys[0]
    def rn(i): return base+i
    L=len(seq)
    i=pos
    out={}
    def d(a,b):
        if a in ca and b in ca: return float(np.linalg.norm(ca[a]-ca[b]))
        return np.nan
    # local Ca-Ca distances (consecutive baseline)
    L_prev=d(rn(i-1),rn(i)); L_next=d(rn(i),rn(i+1)); L_span=d(rn(i-1),rn(i+1))
    out['d_prev']=L_prev; out['d_next']=L_next; out['d_span']=L_span
    if kind=='del':
        # closure strain: span must be closable. Also compare to typical 3.8
        out['seam_strain']=L_span
        out['seam_strain_ratio']=L_span/3.8 if np.isfinite(L_span) else np.nan
        # flanking secondary structure proxy: bfactor (pLDDT) at seam
        out['plddt_seam']=np.nanmean([bfac.get(rn(i-1),np.nan),bfac.get(rn(i),np.nan),bfac.get(rn(i+1),np.nan)])
        out['plddt_drop']=out['plddt_seam']-np.nanmean([v for k,v in bfac.items() if abs(k-rn(i))>5])
    else:
        # insertion: slack in the existing backbone segment
        out['seam_strain']=L_next
        out['seam_strain_ratio']=L_next/3.8 if np.isfinite(L_next) else np.nan
        out['plddt_seam']=np.nanmean([bfac.get(rn(i),np.nan),bfac.get(rn(i+1),np.nan)])
        out['plddt_drop']=out['plddt_seam']-np.nanmean([v for k,v in bfac.items() if abs(k-rn(i))>5])
    # local curvature: angle between (i-1->i) and (i->i+1)
    if all(np.isfinite([L_prev,L_next,L_span])):
        cosv=(L_prev**2+L_next**2-L_span**2)/(2*L_prev*L_next+1e-9)
        out['curvature']=float(np.degrees(np.arccos(np.clip(cosv,-1,1))))
    else: out['curvature']=np.nan
    return out
