"""Feature blocks for the kp benchmark: physics-informed RDKit descriptors and Morgan count fingerprints.
Every block is computed on the protio skeleton."""
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from features import featurize, protio_smiles  # noqa: E402


def morgan(smiles, n=1024):
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n)
    return pd.DataFrame([g.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(protio_smiles(s))) for s in smiles],
                        columns=[f'mfp_{i}' for i in range(n)]).astype(float)


def blocks(smiles, et1_exp=None, need=('phys', 'morgan')):
    """Return dict name -> DataFrame (row-aligned with smiles)."""
    out = {}
    if 'phys' in need:
        out['phys'] = featurize(smiles)
    if 'morgan' in need:
        out['morgan'] = morgan(smiles)
    if et1_exp is not None:
        out['et1'] = pd.DataFrame({'ET1_exp_eV': et1_exp})
    return out


FEATURE_SETS = {
    'Morgan fingerprint': ['morgan'],
    'Physics': ['phys'],
}


def assemble(B, names, ref_cols=None):
    X = pd.concat([B[n].reset_index(drop=True) for n in names], axis=1)
    if ref_cols is not None:
        X = X.reindex(columns=ref_cols).fillna(0)
    return X
