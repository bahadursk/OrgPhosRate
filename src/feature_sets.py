"""Feature blocks for the kp model study. Every block is computed on the protio skeleton."""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from features import featurize, protio_smiles  # noqa: E402

TRAIN_ET1_MEDIAN = None


def morgan(smiles, n=1024):
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n)
    return pd.DataFrame([g.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(protio_smiles(s))) for s in smiles],
                        columns=[f'mfp_{i}' for i in range(n)]).astype(float)


def kisc_transfer(smiles):
    """log10 kISC predicted by the random forest trained on ~1.7k TADF emitters (SOC proxy)."""
    import kp_pipeline as kpp
    b = joblib.load(os.path.join(D, '..', 'results', 'kISC_TADF_transfer.joblib'))
    X, ok = kpp.featurize([protio_smiles(s) for s in smiles])
    X = X.reindex(columns=b['columns']).fillna(b['medians'])
    return pd.Series(b['model'].predict(X), name='pred_log10_kISC_TADF')


def kr_transfer(smiles):
    from transfer_models import predict
    return pd.Series(predict('kr_fluor', smiles), name='pred_log10_kr_fluor')


def taup_transfer(smiles):
    from transfer_models import predict
    return pd.Series(predict('tau_p_RTP', smiles), name='pred_log10_tau_p_RTP')



def _xtb_derived(x):
    x = x.copy()
    x['xtb_T1_reorg_eV'] = x.xtb_ET1_vert_eV - x.xtb_ET1_adia_eV
    return x[['xtb_ET1_adia_eV', 'xtb_ET1_vert_eV', 'xtb_T1_reorg_eV', 'xtb_gap_eV', 'xtb_dq_heavy']]


def blocks(smiles, et1_exp=None, need=('phys', 'kisc', 'kr', 'taup', 'xtb', 'morgan')):
    """Return dict name -> DataFrame (row-aligned with smiles)."""
    out = {}
    if 'phys' in need:
        out['phys'] = featurize(smiles)
    if 'kisc' in need:
        out['kisc'] = kisc_transfer(smiles).to_frame()
    if 'kr' in need:
        out['kr'] = kr_transfer(smiles).to_frame()
    if 'taup' in need:
        out['taup'] = taup_transfer(smiles).to_frame()
    if 'xtb' in need:
        out['xtb'] = _xtb_derived(__import__('xtb_features').lookup(smiles))
    if 'morgan' in need:
        out['morgan'] = morgan(smiles)
    if et1_exp is not None:
        out['et1'] = pd.DataFrame({'ET1_exp_eV': et1_exp})
    return out


FEATURE_SETS = {
    'Morgan fingerprint': ['morgan'],
    'Physics': ['phys'],
    'Physics + kISC': ['phys', 'kisc'],
    'Physics + kISC + kr': ['phys', 'kisc', 'kr'],
    'Physics + kISC + tau_p': ['phys', 'kisc', 'taup'],
    'Physics + xTB': ['phys', 'xtb'],
    'Physics + kISC + xTB': ['phys', 'kisc', 'xtb'],
    'Physics + all transfer + xTB': ['phys', 'kisc', 'kr', 'taup', 'xtb'],
    'Physics + kISC + T1(exp)': ['phys', 'kisc', 'et1'],
}


def assemble(B, names, ref_cols=None):
    X = pd.concat([B[n].reset_index(drop=True) for n in names], axis=1)
    if ref_cols is not None:
        X = X.reindex(columns=ref_cols).fillna(0)
    return X
