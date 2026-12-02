"""Assemble the kp training set from the unified dataset (data/orgphosrate_kp_dataset.csv).

Row rules (documented in the manuscript):
- kp present, SMILES validated by RDKit (tentative structures dropped), single neutral molecule
  (salts and multi-component co-crystals dropped).
- Source S00 (2013 low-temperature protocol, later revised by the same authors) excluded.
- Room temperature (270-320 K) and a solid host (solutions, neat liquids and CT co-crystals dropped).
- Isotopologues map to their protio skeleton for grouping. Deuteration changes knr much more than kp,
  so they stay as separate measurements in the same CV group.
Molecule-level target = median log10(kp) over all rows for that exact structure (isotope-aware). When a
structure has rows with kp_source reported/derived, only those are used ('measured' tier); otherwise its
rows with kp_source = estimate (Phi_isc assumed = 1 - Phi_f) are used ('estimate' tier).
Outputs: training_rows.csv (row level), training_molecules.csv (molecule level), training_set_log.txt,
and the 'used' column of sources.csv.
"""
import os
import numpy as np
import pandas as pd
from rdkit import Chem

D = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(D, '..', 'data')


def protio(smi):
    m = Chem.MolFromSmiles(smi)
    for a in m.GetAtoms():
        a.SetIsotope(0)
    return Chem.MolToSmiles(Chem.RemoveHs(m))


def single_neutral(smi):
    m = Chem.MolFromSmiles(smi)
    return len(Chem.GetMolFrags(m)) == 1 and all(a.GetFormalCharge() == 0 for a in m.GetAtoms())


def main():
    d = pd.read_csv(os.path.join(DATA, 'orgphosrate_kp_dataset.csv'))
    log = [f'rows in unified dataset: {len(d)}']
    k = d[d['kp_s-1'].gt(0)].copy(); log.append(f'rows with kp: {len(k)}')
    k = k[k.smiles_status.eq('valid')]; log.append(f'valid (non-tentative) SMILES: {len(k)}')
    k = k[k.canonical_smiles.map(single_neutral)]; log.append(f'single neutral molecule: {len(k)}')
    k = k[k.source_id != 'S00']; log.append(f'excluding S00 (2013 protocol): {len(k)}')
    k = k[k.temperature_K.isna() | k.temperature_K.between(270, 320)]; log.append(f'room temperature only: {len(k)}')
    k = k[~k.state.isin(['solution', 'liquid', 'CT cocrystal'])]; log.append(f'solid hosts only: {len(k)}')
    k['smiles_iso'] = k.canonical_smiles
    k['smiles_protio'] = k.canonical_smiles.map(protio)
    k['log10_kp'] = np.log10(k['kp_s-1'])
    k['kp_tier'] = np.where(k.kp_source.isin(['reported', 'derived']), 'measured', 'estimate')
    # multi-peak entries such as '506,539' -> first (highest-energy) peak
    k['lambda_p_nm'] = pd.to_numeric(k.lambda_p_nm.astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')
    k['ET1_exp_eV'] = 1239.84 / k['lambda_p_nm']
    # keep the best tier per exact structure
    best = k.groupby('smiles_iso').kp_tier.transform(lambda s: 'measured' if (s == 'measured').any() else 'estimate')
    k['used_for_target'] = k.kp_tier.eq(best)
    rows = k[['record_id', 'source_id', 'molecular_class', 'label', 'name', 'smiles_iso', 'smiles_protio', 'deuterated',
              'host', 'state', 'phi_f', 'phi_isc', 'phi_p', 'tau_p_s', 'lambda_p_nm', 'ET1_exp_eV', 'kp_s-1', 'log10_kp',
              'kp_source', 'kp_tier', 'used_for_target', 'kp_calc_s-1', 'knr_T_s-1', 'doi', 'source_loc']]
    rows.to_csv(os.path.join(DATA, 'training_rows.csv'), index=False)

    u = rows[rows.used_for_target]
    g = u.groupby('smiles_iso')
    mol = g.agg(smiles_protio=('smiles_protio', 'first'), deuterated=('deuterated', 'first'), name=('name', 'first'),
                molecular_class=('molecular_class', 'first'), kp_tier=('kp_tier', 'first'),
                n_measurements=('log10_kp', 'size'), log10_kp=('log10_kp', 'median'), log10_kp_sd=('log10_kp', 'std'),
                lambda_p_nm=('lambda_p_nm', 'median'), ET1_exp_eV=('ET1_exp_eV', 'median'),
                tau_p_s=('tau_p_s', 'median'), phi_p=('phi_p', 'median'),
                kp_calc=('kp_calc_s-1', 'median'), kp_sources=('kp_source', lambda s: ';'.join(sorted(set(s)))),
                source_ids=('source_id', lambda s: ';'.join(sorted(set(s)))),
                dois=('doi', lambda s: ';'.join(sorted(set(s))))).reset_index()
    mol = mol.rename(columns={'smiles_iso': 'smiles'}).sort_values(['molecular_class', 'name']).reset_index(drop=True)
    mol.to_csv(os.path.join(DATA, 'training_molecules.csv'), index=False)

    src = pd.read_csv(os.path.join(DATA, 'sources.csv'))
    tr = rows.groupby('source_id').size()
    src['n_training_rows'] = src.source_id.map(tr).fillna(0).astype(int)
    note = {'S00': 'excluded (2013 protocol)', 'S50': 'external benchmark (77 K)'}

    def used(r):
        if r.source_id in note:
            return note[r.source_id]
        if r.n_training_rows > 0:
            return 'training'
        if r.n_rows == 0:
            return 'no data extracted'
        return 'no RT solid-state kp for a single neutral molecule'
    src['used'] = [used(r) for r in src.itertuples()]
    src = src.drop(columns=[c for c in ('access_status', 'data_extracted', 'extraction') if c in src])
    src.to_csv(os.path.join(DATA, 'sources.csv'), index=False)

    log += [f'final rows: {len(rows)} ({int(rows.used_for_target.sum())} used for molecule targets)',
            f'unique structures (isotope-aware): {len(mol)}',
            f'unique protio skeletons (CV groups): {mol.smiles_protio.nunique()}',
            f'source papers: {rows.source_id.nunique()}',
            'molecules by kp tier: ' + ', '.join(f'{a} {b}' for a, b in mol.kp_tier.value_counts().items()),
            'molecules by kp_source: ' + ', '.join(f'{a} {b}' for a, b in mol.kp_sources.value_counts().items()),
            f'log10 kp range {mol.log10_kp.min():.2f} to {mol.log10_kp.max():.2f}',
            'within-structure SD of log10 kp across hosts/papers (structures with >1 measurement): median '
            f'{mol.log10_kp_sd.dropna().median():.2f}, mean {mol.log10_kp_sd.dropna().mean():.2f} (n={mol.log10_kp_sd.notna().sum()})',
            'molecules by class:'] + [f'  {c}: {n}' for c, n in mol.molecular_class.value_counts().items()]
    open(os.path.join(DATA, 'training_set_log.txt'), 'w').write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
