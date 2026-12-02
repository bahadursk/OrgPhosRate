"""Per-paper JSON extraction records (data/extraction/records/records_S*.json) -> data/extraction/records_table.csv,
with RDKit validation. Merged with the literature table into the unified dataset by ../build_dataset.py.
kp_source: 'reported' (paper value), 'derived' (Phi_p/(Phi_isc*tau_p) computed here), '' (not available).
"""
import json, glob, os, csv
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, Lipinski, inchi
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'extraction')
SRC = os.path.join(D, '..', 'sources.csv')
papers = {r['source_id']: r for r in csv.DictReader(open(SRC))}
cols = ['source_id','year','journal','doi','label','name','smiles','smiles_status','canonical_smiles','inchikey','formula','mw','heavy_atoms','n_rings','n_aromatic_rings','n_rot_bonds','tpsa','clogp','hba','hbd','frac_csp3','n_N','n_O','n_S','n_Se','n_P','n_Si','n_Ge','n_Br','n_heavy_elem_Z_gt_17','n_D','isotope_note',
        'host','doping','temperature_K','atmosphere','excitation_nm',
        'phi_f','tau_f_ns','lambda_f_nm','kr_S_s-1','kISC_s-1','phi_isc','phi_isc_TA','phi_isc_cond',
        'phi_p','tau_p_s','lambda_p_nm','kp_s-1','kp_source','kp_method','knr_T_s-1','kq_s-1','knr_plus_kq_RT_s-1','phi_t','kp_calc_s-1',
        'ES1_exp_eV','ES1_calc_eV','ET1_calc_eV','E_T_00_nm','dEST_exp_eV','dEST_calc_eV','kISC_derived_s-1','kRISC_derived_s-1','phi_p_air','phi_TADF','tau_TADF_s','source_loc']
out = []
for f in sorted(glob.glob(os.path.join(D, 'records', 'records_S*.json'))):
    J = json.load(open(f)); P = papers.get(J['paper'], {})
    for r in J['rows']:
        row = {**J.get('common', {}), **r}
        o = {c: '' for c in cols}
        for k, v in row.items():
            if k in o: o[k] = v
        o['isotope_note'] = row.get('isotope', '')
        o.update(source_id=J['paper'], doi=J['doi'], year=P.get('year',''), journal=P.get('journal',''))
        smi = row.get('smiles') or ''
        if not smi and row.get('smiles_tentative'):
            smi = row['smiles_tentative']; o['smiles'] = smi; o['smiles_status'] = 'tentative'
        if smi:
            m = Chem.MolFromSmiles(smi)
            if m is None: o['smiles_status'] = 'INVALID'
            else:
                o['smiles_status'] = o['smiles_status'] or 'valid'
                if row.get('deuterate') == 'all':
                    mh = Chem.AddHs(m)
                    for a in mh.GetAtoms():
                        if a.GetAtomicNum() == 1: a.SetIsotope(2)
                    m = Chem.RemoveHs(mh, implicitOnly=False, updateExplicitCount=False, sanitize=True) if False else mh
                    o['isotope_note'] = o['isotope_note'] or 'perdeuterated (canonical_smiles carries [2H])'
                o['canonical_smiles'] = Chem.MolToSmiles(m)
                o['formula'] = rdMolDescriptors.CalcMolFormula(m); o['mw'] = round(Descriptors.MolWt(m), 2)
                m0 = Chem.RemoveHs(m) if m.GetNumAtoms() != Chem.MolFromSmiles(smi).GetNumAtoms() else m
                el = [a.GetSymbol() for a in m0.GetAtoms()]
                o.update(inchikey=inchi.MolToInchiKey(m), heavy_atoms=m0.GetNumHeavyAtoms(),
                         n_rings=rdMolDescriptors.CalcNumRings(m0), n_aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(m0),
                         n_rot_bonds=rdMolDescriptors.CalcNumRotatableBonds(m0), tpsa=round(rdMolDescriptors.CalcTPSA(m0),2),
                         clogp=round(Crippen.MolLogP(m0),2), hba=Lipinski.NumHAcceptors(m0), hbd=Lipinski.NumHDonors(m0),
                         frac_csp3=round(rdMolDescriptors.CalcFractionCSP3(m0),3),
                         n_N=el.count('N'), n_O=el.count('O'), n_S=el.count('S'), n_Se=el.count('Se'), n_P=el.count('P'),
                         n_Si=el.count('Si'), n_Ge=el.count('Ge'), n_Br=el.count('Br'),
                         n_heavy_elem_Z_gt_17=sum(1 for a in m0.GetAtoms() if a.GetAtomicNum() > 17),
                         n_D=sum(1 for a in m.GetAtoms() if a.GetAtomicNum()==1 and a.GetIsotope()==2))
        else:
            o['smiles_status'] = 'missing (structure only in figure/SI)'
        if o['kp_s-1'] != '':
            o['kp_source'] = row.get('kp_source_override', 'reported')
        else:
            try:
                pi = float(row['phi_isc']); pp = float(row['phi_p']); t = float(row['tau_p_s'])
                o['kp_s-1'] = round(pp/(pi*t), 4); o['kp_source'] = 'derived'
                o['kp_method'] = 'derived here: Phi_p/(Phi_isc*tau_p)'
            except (KeyError, ValueError, TypeError):
                pass
        out.append(o)
with open(os.path.join(D, 'records_table.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)
print(len(out), 'rows;', sum(1 for o in out if o['kp_s-1'] != ''), 'with kp;',
      sum(1 for o in out if o['smiles_status'] == 'valid'), 'valid SMILES;',
      sum(1 for o in out if o['smiles_status'] == 'INVALID'), 'invalid')
