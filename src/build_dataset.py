"""Build the unified OrgPhosRate dataset from the two extraction formats.

Inputs (data/extraction/):
  records_table.csv     per-paper JSON records (records/records_S*.json), built by extraction/records_to_table.py
  literature_table.csv  literature records in extraction/literature_records.py, built by extraction/literature_to_table.py
Both are harmonised into one schema. Every row keeps its source_id, DOI, table/figure location (source_loc)
and kp_source flag (reported / derived / estimate). The top-level organisation is by molecular class
(features.molecular_class), not by where the data came from.

Outputs:
  data/orgphosrate_kp_dataset.csv  one row per molecule x condition
  data/molecules.csv               one row per unique structure (isotope-aware)
  data/sources.csv                 every paper screened, with row counts (updated in place)
"""
import os
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from features import molecular_class, protio_smiles

RDLogger.DisableLog('rdApp.*')
D = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(D, '..', 'data')
EX = os.path.join(DATA, 'extraction')

COLS = ['record_id', 'molecular_class', 'source_id', 'doi', 'citation', 'source_loc', 'label', 'name',
        'smiles', 'smiles_status', 'canonical_smiles', 'smiles_protio', 'inchikey', 'formula', 'mw', 'deuterated', 'isotope_note',
        'host', 'state', 'doping', 'temperature_K', 'atmosphere',
        'phi_f', 'tau_f_ns', 'lambda_f_nm', 'kr_S_s-1', 'kISC_s-1', 'phi_isc', 'phi_isc_method', 'phi_p', 'tau_p_s', 'lambda_p_nm',
        'kp_s-1', 'kp_source', 'kp_method', 'knr_T_s-1', 'kq_s-1', 'kp_calc_s-1', 'ET1_calc_eV']


def state_of(host, state=''):
    h = f'{host} {state}'.lower()
    if 'ct cocrystal' in h:
        return 'CT cocrystal'
    if 'solution' in h or ' m,' in h or 'cyclohexane' in h:
        return 'solution'
    if 'liquid' in h:
        return 'liquid'
    if 'crystal' in h or 'neat' in h or 'powder' in h:
        return 'crystal'
    return 'amorphous solid / doped film'


def main():
    src = pd.read_csv(os.path.join(DATA, 'sources.csv'))
    doi2id = {d: s for d, s in zip(src.doi, src.source_id) if isinstance(d, str)}
    cit2id = {c: s for c, s in zip(src.citation, src.source_id) if isinstance(c, str)}

    r = pd.read_csv(os.path.join(EX, 'records_table.csv'))
    a = pd.DataFrame({
        'source_id': r.source_id, 'doi': r.doi, 'citation': r.source_id.map(dict(zip(src.source_id, src.citation))), 'source_loc': r.source_loc,
        'label': r.label, 'name': r.name, 'smiles': r.smiles, 'smiles_status': r.smiles_status,
        'canonical_smiles': r.canonical_smiles, 'inchikey': r.inchikey, 'formula': r.formula, 'mw': r.mw,
        'isotope_note': r.isotope_note, 'n_D': r.n_D, 'host': r.host, 'state': [state_of(h) for h in r.host],
        'doping': r.doping, 'temperature_K': r.temperature_K, 'atmosphere': r.atmosphere,
        'phi_f': r.phi_f, 'tau_f_ns': r.tau_f_ns, 'lambda_f_nm': r.lambda_f_nm, 'kr_S_s-1': r['kr_S_s-1'], 'kISC_s-1': r['kISC_s-1'],
        'phi_isc': r.phi_isc, 'phi_isc_method': r.phi_isc_cond.fillna('as reported in the paper (usually 1 - Phi_f)'),
        'phi_p': r.phi_p, 'tau_p_s': r.tau_p_s, 'lambda_p_nm': r.lambda_p_nm, 'kp_s-1': r['kp_s-1'], 'kp_source': r.kp_source,
        'kp_method': r.kp_method, 'knr_T_s-1': r['knr_T_s-1'], 'kq_s-1': r['kq_s-1'], 'kp_calc_s-1': r['kp_calc_s-1'],
        'ET1_calc_eV': r.ET1_calc_eV})
    l = pd.read_csv(os.path.join(EX, 'literature_table.csv'))
    sid = [doi2id[d] if isinstance(d, str) else cit2id[c] for d, c in zip(l.doi, l.source)]
    kp_method = np.where(l.kp_source.eq('reported'), 'reported by the paper', l.kp_est_method)
    b = pd.DataFrame({
        'source_id': sid, 'doi': l.doi, 'citation': l.source, 'source_loc': l.source_loc, 'label': l.label, 'name': l.name,
        'smiles': l.smiles, 'smiles_status': l.smiles_status, 'canonical_smiles': l.canonical_smiles, 'inchikey': l.inchikey,
        'formula': l.formula, 'mw': l.mw, 'isotope_note': '', 'n_D': 0, 'host': l.host,
        'state': [state_of(h, s) for h, s in zip(l.host, l.state)], 'doping': l.doping, 'temperature_K': l.temperature_K,
        'atmosphere': l.atmosphere, 'phi_f': l.phi_f, 'tau_f_ns': l.tau_f_ns, 'lambda_f_nm': l.lambda_f_nm,
        'kr_S_s-1': l.kr_S, 'kISC_s-1': l.kISC, 'phi_isc': l.phi_isc, 'phi_isc_method': l.phi_isc_method,
        'phi_p': l.phi_p, 'tau_p_s': l.tau_p_s, 'lambda_p_nm': l.lambda_p_nm, 'kp_s-1': l.kp_best, 'kp_source': l.kp_source,
        'kp_method': kp_method, 'knr_T_s-1': l.knr_reported.fillna(l.knr_T_est), 'kq_s-1': np.nan, 'kp_calc_s-1': l.kp_calc,
        'ET1_calc_eV': np.nan})
    d = pd.concat([a, b], ignore_index=True)
    d.loc[d['kp_s-1'].isna(), 'kp_source'] = np.nan
    has = d.canonical_smiles.notna()
    d.loc[has, 'smiles_protio'] = d.loc[has, 'canonical_smiles'].map(protio_smiles)
    d.loc[has, 'molecular_class'] = d.loc[has, 'canonical_smiles'].map(molecular_class)
    d['molecular_class'] = d.molecular_class.fillna('unassigned (no structure)')
    d['deuterated'] = (d.n_D.fillna(0) > 0) | d.isotope_note.fillna('').str.contains('deuter', case=False)
    d = d.sort_values(['molecular_class', 'source_id', 'label'], kind='stable').reset_index(drop=True)
    d['record_id'] = [f'R{i + 1:04d}' for i in range(len(d))]
    d = d[COLS]
    d.to_csv(os.path.join(DATA, 'orgphosrate_kp_dataset.csv'), index=False)

    m = d[d.canonical_smiles.notna()].groupby('canonical_smiles').agg(
        smiles_protio=('smiles_protio', 'first'), molecular_class=('molecular_class', 'first'), name=('name', 'first'),
        formula=('formula', 'first'), mw=('mw', 'first'), deuterated=('deuterated', 'first'),
        n_rows=('record_id', 'size'), n_rows_with_kp=('kp_s-1', lambda s: int(s.notna().sum())),
        source_ids=('source_id', lambda s: ';'.join(sorted(set(s)))),
        dois=('doi', lambda s: ';'.join(sorted(set(s.dropna()))))).reset_index().rename(columns={'canonical_smiles': 'smiles'})
    m = m.sort_values(['molecular_class', 'name']).reset_index(drop=True)
    m.to_csv(os.path.join(DATA, 'molecules.csv'), index=False)

    cnt = d.groupby('source_id').agg(n_rows=('record_id', 'size'), n_rows_with_kp=('kp_s-1', lambda s: int(s.notna().sum())))
    src = src.drop(columns=[c for c in ('n_rows', 'n_rows_with_kp') if c in src]).merge(cnt, left_on='source_id', right_index=True, how='left')
    src[['n_rows', 'n_rows_with_kp']] = src[['n_rows', 'n_rows_with_kp']].fillna(0).astype(int)
    src.to_csv(os.path.join(DATA, 'sources.csv'), index=False)
    print(f'{len(d)} rows, {int(d["kp_s-1"].notna().sum())} with kp, {len(m)} structures, {d.source_id.nunique()} sources with rows')
    print(d.groupby('molecular_class').agg(rows=('record_id', 'size'), structures=('canonical_smiles', 'nunique')).to_string())


if __name__ == '__main__':
    main()
