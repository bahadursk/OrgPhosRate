"""Molecule-level data pools for the model study (all built from data/orgphosrate_kp_dataset.csv).

  solid     : the training set (training_molecules.csv): RT, solid host, measured + estimated kp
  measured  : solid pool restricted to kp_tier == measured (kp_source reported/derived)
  solution  : extra RT solution-phase kp for single neutral molecules not already in the solid pool
  77K       : de Souza et al. 2019 benchmark (kp at 77 K), metal-free, not in the RT pools
"""
import os
import numpy as np
import pandas as pd
from rdkit import Chem
from features import molecular_class, protio_smiles
from build_training_set import single_neutral

D = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(D, '..', 'data')


def solid():
    m = pd.read_csv(os.path.join(DATA, 'training_molecules.csv'))
    m['pool'] = 'RT solid'
    return m


def solution_extra():
    d = pd.read_csv(os.path.join(DATA, 'orgphosrate_kp_dataset.csv'))
    s = d[d['kp_s-1'].gt(0) & d.smiles_status.eq('valid') & d.state.eq('solution') & d.source_id.ne('S00')
          & (d.temperature_K.isna() | d.temperature_K.between(270, 320))].copy()
    s = s[s.canonical_smiles.map(single_neutral)]
    s['log10_kp'] = np.log10(s['kp_s-1'])
    s['kp_tier'] = np.where(s.kp_source.isin(['reported', 'derived']), 'measured', 'estimate')
    m = s.groupby('canonical_smiles').agg(smiles_protio=('smiles_protio', 'first'), name=('name', 'first'),
                                          molecular_class=('molecular_class', 'first'), kp_tier=('kp_tier', 'first'),
                                          log10_kp=('log10_kp', 'median'), source_ids=('source_id', lambda x: ';'.join(sorted(set(x)))),
                                          dois=('doi', lambda x: ';'.join(sorted(set(x))))).reset_index().rename(columns={'canonical_smiles': 'smiles'})
    m = m[~m.smiles.isin(solid().smiles)]
    m['pool'] = 'RT solution'
    return m


def benchmark_77K():
    e = pd.read_csv(os.path.join(DATA, 'external', 'kp_77K_benchmark.csv'))
    e = e[~e.has_metal.astype(str).str.lower().eq('true')].copy()
    e['smiles'] = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in e.smiles]
    e['smiles_protio'] = e.smiles.map(protio_smiles)
    e['molecular_class'] = e.smiles.map(molecular_class)
    e['log10_kp'] = np.log10(e.kp)
    e['tddft_log10_kp'] = np.log10(e['kp_theo_B3LYP_s-1'])
    e['kp_tier'] = 'measured (77 K)'
    e['source_ids'] = 'S50'
    e['dois'] = '10.1021/acs.jctc.8b00841'
    e['pool'] = '77 K'
    rt = set(solid().smiles_protio) | set(solution_extra().smiles_protio)
    e['in_RT_pool'] = e.smiles_protio.isin(rt)
    return e
