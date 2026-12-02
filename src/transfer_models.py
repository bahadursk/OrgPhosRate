"""Auxiliary-task transfer models used as extra kp features (optional; kept only if they help kp).

  kr_fluor  : log10 fluorescence radiative rate kr(S1) from Deep4Chem (kr = PLQY / tau), ~2.5k molecules.
              Proxy for the singlet transition dipole that T1 borrows through SOC.
  tau_p_RTP : log10 phosphorescence lifetime of ~215 organic RTP emitters (Wu & Troisi RTP database).
              Molecules whose protio skeleton is in the kp pool (training set, solution rows, 77 K benchmark)
              are removed first so no kp molecule's own lifetime leaks into its feature.
The existing kISC transfer model (results/kISC_TADF_transfer.joblib, TADF ISC rates) is built by kp_pipeline.py.
All three use the kp_pipeline.featurize descriptor set (RDKit 2D + motifs + Morgan counts) and a random forest.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import kp_pipeline as kpp  # noqa: E402
from features import protio_smiles  # noqa: E402

KPDATA = os.environ.get('KP_AUX_DATA', os.path.join(D, '..', '..', 'kp_model', 'data', 'model_ready'))
OUT = os.path.join(D, '..', 'results')


def fit(smiles, y, name, target):
    X, ok = kpp.featurize(smiles)
    y = np.asarray(y)[ok]
    med = X.median()
    X = X.fillna(med)
    keep = X.columns[X.std() > 0]
    X = X[keep]
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.3, n_jobs=-1, random_state=0,
                              oob_score=True).fit(X, y)
    print(f'{name}: n={len(y)}, OOB R2 {m.oob_score_:.2f}')
    joblib.dump({'model': m, 'columns': list(keep), 'medians': med[keep], 'target': target, 'n_train': int(len(y)),
                 'oob_r2': float(m.oob_score_)}, os.path.join(OUT, f'{name}_transfer.joblib'), compress=3)


def predict(name, smiles):
    b = joblib.load(os.path.join(OUT, f'{name}_transfer.joblib'))
    X, ok = kpp.featurize([protio_smiles(s) for s in smiles])
    X = X.reindex(columns=b['columns']).fillna(b['medians'])
    return b['model'].predict(X)


def main():
    kr = pd.read_csv(os.path.join(KPDATA, 'kr_fluor.csv'))
    kr = kr[kr.kr_fluor > 0]
    fit(kr.smiles.tolist(), np.log10(kr.kr_fluor), 'kr_fluor', 'log10 kr(S1) fluorescence, s-1')
    tp = pd.read_csv(os.path.join(KPDATA, 'tau_p_RTP.csv'))
    tp = tp[tp.tau_p_s > 0].copy()
    tp['p'] = [protio_smiles(s) if s == s else None for s in tp.smiles]
    pool = set(pd.read_csv(os.path.join(D, '..', 'data', 'orgphosrate_kp_dataset.csv')).smiles_protio.dropna())
    pool |= {protio_smiles(s) for s in pd.read_csv(os.path.join(D, '..', 'data', 'external', 'kp_77K_benchmark.csv')).smiles}
    n0 = len(tp)
    tp = tp[tp.p.notna() & ~tp.p.isin(pool)]
    print(f'tau_p: removed {n0 - len(tp)} molecules that are in the kp pool')
    fit(tp.p.tolist(), np.log10(tp.tau_p_s), 'tau_p_RTP', 'log10 tau_p (s), RTP')


if __name__ == '__main__':
    main()
