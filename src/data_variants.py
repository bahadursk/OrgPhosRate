"""Training-pool variants and uncertainty calibration for the leading models.

Pools: measured only | measured + estimates (default) | estimates down-weighted (w = 0.5) |
       + RT solution-phase kp | + RT solution + 77 K benchmark.
All variants are scored on the same molecules: out-of-fold predictions for the RT-solid molecules with measured
kp ('core'), all RT-solid molecules, and the ketone/aldehyde class, under grouped CV (10 repeats) and LOCO.
Uncertainty: Gaussian-process predictive SD and tree-ensemble spread, from grouped CV and LOCO.
Outputs: results/benchmark/data_variants.csv, uncertainty.csv, uncertainty_oof.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from benchmark_models import (OUT, cv_folds, fit_predict, load_all, loco_folds, make_models, metrics,  # noqa: E402
                              run_cv)
from feature_sets import FEATURE_SETS, assemble  # noqa: E402

from model_selection import select_main  # noqa: E402
FSET = os.environ.get('KP_FSET') or select_main(os.path.join(OUT, 'model_comparison.csv'))[1]  # released model's features
MODELS = os.environ.get('KP_VARIANT_MODELS', 'Extra trees;LightGBM;Gaussian process').split(';')
KET = 'Ketones and aldehydes (n-pi*)'


def main():
    allm, B = load_all()
    X_all = assemble(B, FEATURE_SETS[FSET])
    solid = (allm.pool == 'RT solid').values
    keep = X_all.columns[X_all[solid].std() > 0]
    X_all = X_all[keep]
    ext77 = ((allm.pool == '77 K') & ~allm.in_RT_pool.fillna(False).astype(bool)).values
    sol = (allm.pool == 'RT solution').values
    meas = (allm.kp_tier == 'measured').values
    pools = {
        'measured only': solid & meas,
        'measured + estimates (default)': solid,
        'estimates down-weighted (w=0.5)': solid,
        '+ RT solution kp': solid | sol,
        '+ RT solution + 77 K': solid | sol | ext77,
    }
    rows = []
    for mname in MODELS:
        model = make_models(0)[mname]
        for pname, mask in pools.items():
            if 'weighted' in pname and mname == 'Gaussian process':
                continue  # GP regression has no sample weights
            idx = np.where(mask)[0]
            P = allm.iloc[idx].reset_index(drop=True)
            X = X_all.iloc[idx].reset_index(drop=True)
            y = P.log10_kp.values
            w = np.where(P.kp_tier.eq('estimate'), 0.5, 1.0) if 'weighted' in pname else None
            folds = cv_folds(P.smiles_protio.values)
            oofs, _ = run_cv(model, X, y, folds, w)
            core = (P.pool.eq('RT solid') & P.kp_tier.eq('measured')).values
            sl = P.pool.eq('RT solid').values
            ket = (P.molecular_class.eq(KET) & sl).values
            r = dict(model=mname, features=FSET, pool=pname, n_train=len(y))
            for tag, k in (('core', core), ('solid', sl), ('ketones', ket)):
                mm = pd.DataFrame([metrics(y[k], o[k]) for o in oofs]).mean()
                r.update({f'CV_{tag}_MAE': mm.MAE, f'CV_{tag}_R2': mm.R2, f'CV_{tag}_Spearman': mm.Spearman,
                          f'CV_{tag}_bias': mm.bias, f'n_{tag}': int(k.sum())})
            # LOCO on solid-pool classes; molecules of the held-out class from every source are removed
            lo = np.full(len(y), np.nan)
            # classes are defined on the full RT-solid pool so every variant holds out the same classes
            for c, tr, te in loco_folds(allm[solid].molecular_class.values):
                te_all = np.where(P.molecular_class.values == c)[0]
                tr_all = np.where(P.molecular_class.values != c)[0]
                lo[te_all] = fit_predict(model, X, y, tr_all, te_all, w)[0]
            k = sl & ~np.isnan(lo)
            for kk, v in metrics(y[k], lo[k]).items():
                r[f'LOCO_solid_{kk}'] = v
            k = core & ~np.isnan(lo)
            for kk, v in metrics(y[k], lo[k]).items():
                r[f'LOCO_core_{kk}'] = v
            r['n_LOCO_core'] = int(k.sum())
            if not ext77[idx].any():
                from sklearn.base import clone
                m = clone(model)
                if w is None:
                    m.fit(X, y)
                elif hasattr(m, 'steps'):
                    m.fit(X, y, **{f'{m.steps[-1][0]}__sample_weight': w})
                else:
                    m.fit(X, y, sample_weight=w)
                Xe = X_all[ext77].reset_index(drop=True)
                pe = m.predict(Xe)
                for kk, v in metrics(allm[ext77].log10_kp.values, pe).items():
                    r[f'EXT77K_{kk}'] = v
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'data_variants.csv'), index=False)

    # uncertainty, default pool
    idx = np.where(solid)[0]
    P = allm.iloc[idx].reset_index(drop=True)
    X = X_all.iloc[idx].reset_index(drop=True)
    y = P.log10_kp.values
    folds = cv_folds(P.smiles_protio.values, repeats=3)
    urows, uo = [], P[['smiles', 'name', 'molecular_class', 'log10_kp']].copy()
    for mname in ('Gaussian process', 'Extra trees', 'Random forest'):
        model = make_models(0)[mname]
        oofs, sds = run_cv(model, X, y, folds, with_std=True)
        p, s = oofs.mean(0), sds.mean(0)
        lo, ls = np.full(len(y), np.nan), np.full(len(y), np.nan)
        for c, tr, te in loco_folds(P.molecular_class.values):
            lo[te], ls[te] = fit_predict(model, X, y, tr, te, return_std=True)
        for split, pp, ss in (('grouped CV', p, s), ('LOCO', lo, ls)):
            k = ~np.isnan(pp)
            err = np.abs(pp[k] - y[k])
            # single variance-rescaling factor fitted on grouped CV (reported separately)
            urows.append(dict(model=mname, features=FSET, split=split, n=int(k.sum()), MAE=err.mean(),
                              mean_sigma=ss[k].mean(), frac_within_1sigma=np.mean(err <= ss[k]),
                              frac_within_2sigma=np.mean(err <= 2 * ss[k]),
                              spearman_err_sigma=spearmanr(err, ss[k]).correlation,
                              NLL=float(np.mean(-norm.logpdf(y[k], pp[k], np.maximum(ss[k], 1e-3))))))
        uo[f'{mname} CV pred'], uo[f'{mname} CV sigma'] = p, s
        uo[f'{mname} LOCO pred'], uo[f'{mname} LOCO sigma'] = lo, ls
        print(urows[-2:], flush=True)
    pd.DataFrame(urows).to_csv(os.path.join(OUT, 'uncertainty.csv'), index=False)
    uo.to_csv(os.path.join(OUT, 'uncertainty_oof.csv'), index=False)


if __name__ == '__main__':
    main()
