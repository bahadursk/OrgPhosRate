"""External test of the released kp models on the de Souza et al. 2019 benchmark (10.1021/acs.jctc.8b00841):
experimental kp at 77 K for small organic molecules, with their TDDFT/path-integral values for comparison.
Metal complexes and molecules whose protio skeleton is in the training pool are removed.
Outputs: results/external_predictions.csv, results/external_summary.json
"""
import json
import os
import sys

import joblib
import numpy as np
from scipy.stats import spearmanr

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from feature_sets import assemble, blocks  # noqa: E402
from pools import benchmark_77K  # noqa: E402

OUT = os.path.join(D, '..', 'results')


def predict(bundle, smiles):
    B = blocks(list(smiles), need=set(bundle['blocks']))
    X = assemble(B, bundle['blocks'], ref_cols=bundle['columns'])
    return bundle['model'].predict(X)


def main():
    e = benchmark_77K()
    removed = e[e.in_RT_pool].name.tolist()
    e = e[~e.in_RT_pool].reset_index(drop=True)
    summ = {'n': int(len(e)), 'removed_as_in_training': removed}
    train_mean = __import__('pools').solid().log10_kp.mean()
    for tag, f in (('main', 'kp_model.joblib'), ('fast', 'kp_model_fast.joblib')):
        p = predict(joblib.load(os.path.join(OUT, f)), e.smiles)
        e[f'pred_{tag}'] = p
        summ[tag] = dict(MAE=float(np.mean(np.abs(p - e.log10_kp))), spearman=float(spearmanr(p, e.log10_kp).correlation))
    summ['TDDFT'] = dict(MAE=float(np.mean(np.abs(e.tddft_log10_kp - e.log10_kp))),
                         spearman=float(spearmanr(e.tddft_log10_kp, e.log10_kp).correlation))
    summ['mean_predictor_MAE'] = float(np.mean(np.abs(e.log10_kp - train_mean)))
    e[['name', 'smiles', 'molecular_class', 'log10_kp', 'tddft_log10_kp', 'pred_main', 'pred_fast']].to_csv(
        os.path.join(OUT, 'external_predictions.csv'), index=False)
    json.dump(summ, open(os.path.join(OUT, 'external_summary.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
