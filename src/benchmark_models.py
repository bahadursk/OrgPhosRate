"""Comparative study of kp models (manuscript Table 2 / Fig. 3 and SI).

For every feature set x model:
  * grouped 5-fold CV by protio skeleton, 10 repeats (MAE, RMSE, R2, Spearman; also on the measured-kp subset
    and per molecular class, with the signed bias),
  * leave-one-class-out (LOCO): each molecular class with >= 3 molecules is held out in turn,
  * external test on the de Souza 2019 77 K benchmark (molecules not in the training pool).
Then data-pool variants (measured only / + estimates / + RT solution / + 77 K) for the leading models, and
the uncertainty calibration of the Gaussian process and of the tree ensembles.
The message-passing neural networks (Chemprop) are run by mpnn_benchmark.py on the same splits.
Outputs in results/benchmark/.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, spearmanr
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from feature_sets import FEATURE_SETS, assemble, blocks  # noqa: E402
from pools import benchmark_77K, solid, solution_extra  # noqa: E402

OUT = os.path.join(D, '..', 'results', 'benchmark')
os.makedirs(OUT, exist_ok=True)
REPEATS = int(os.environ.get('KP_REPEATS', 10))
MIN_CLASS = 3


def make_models(seed=0):
    import lightgbm as lgb
    return {
        'Mean baseline': DummyRegressor(),
        'Ridge': make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
        'SVR (RBF)': make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.1, gamma='scale')),
        'Gaussian process': make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel(1.0) * Matern(length_scale=3.0, nu=2.5) + WhiteKernel(0.1),
            normalize_y=True, random_state=seed, n_restarts_optimizer=2)),
        'Random forest': RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                               random_state=seed, n_jobs=1),
        'Extra trees': ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                           random_state=seed, n_jobs=1),
        'LightGBM': lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=7, min_child_samples=4,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                                      random_state=seed, verbose=-1, n_jobs=1),
    }


MODEL_NAMES = list(make_models().keys())


def metrics(y, p):
    if len(y) < 2:
        return dict(MAE=float(np.mean(np.abs(y - p))), RMSE=np.nan, R2=np.nan, Spearman=np.nan, bias=float(np.mean(p - y)))
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=r2_score(y, p),
                Spearman=spearmanr(y, p).correlation if len(y) > 2 else np.nan, bias=float(np.mean(p - y)))


def cv_folds(groups, repeats=REPEATS, k=5):
    uniq = np.array(sorted(set(groups)))
    out = []
    for r in range(repeats):
        perm = dict(zip(uniq, np.random.RandomState(r).permutation(len(uniq))))
        gc = np.array([perm[g] for g in groups])
        out.append([(tr, te) for tr, te in GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=gc)])
    return out


def loco_folds(classes, eval_mask=None):
    cls = pd.Series(classes).value_counts()
    keep = [c for c in cls.index if cls[c] >= MIN_CLASS and c != 'other']
    return [(c, np.where(classes != c)[0], np.where(classes == c)[0]) for c in sorted(keep)]


def fit_predict(model, X, y, tr, te, w=None, return_std=False):
    m = clone(model)
    kw = {}
    if w is not None:
        step = m.steps[-1][0] if hasattr(m, 'steps') else None
        kw = {f'{step}__sample_weight': w[tr]} if step else {'sample_weight': w[tr]}
    try:
        m.fit(X.iloc[tr], y[tr], **kw)
    except TypeError:
        m.fit(X.iloc[tr], y[tr])
    p = m.predict(X.iloc[te])
    if not return_std:
        return p, None
    return p, predictive_std(m, X.iloc[te])


def predictive_std(m, Xte):
    est = m.steps[-1][1] if hasattr(m, 'steps') else m
    if isinstance(est, GaussianProcessRegressor):
        Z = m[:-1].transform(Xte)
        return est.predict(Z, return_std=True)[1]
    if hasattr(est, 'estimators_'):
        return np.std([t.predict(Xte.values) for t in est.estimators_], axis=0)
    return None


def run_cv(model, X, y, folds, w=None, with_std=False):
    oofs, stds = [], []
    for rep in folds:
        oof, sd = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in rep:
            p, s = fit_predict(model, X, y, tr, te, w, with_std)
            oof[te] = p
            if s is not None:
                sd[te] = s
        oofs.append(oof)
        stds.append(sd)
    return np.array(oofs), np.array(stds)


def evaluate_combo(fname, mname, X, y, groups, classes, tiers, folds, lfolds, Xe, ye, w=None):
    model = make_models(0)[mname]
    oofs, _ = run_cv(model, X, y, folds, w)
    per = pd.DataFrame([metrics(y, o) for o in oofs])
    meas = tiers == 'measured'
    per_m = pd.DataFrame([metrics(y[meas], o[meas]) for o in oofs])
    oof = oofs.mean(0)
    row = dict(features=fname, model=mname, n=len(y))
    for k in ('MAE', 'RMSE', 'R2', 'Spearman'):
        row[f'CV_{k}'] = per[k].mean(); row[f'CV_{k}_sd'] = per[k].std()
        row[f'CVmeasured_{k}'] = per_m[k].mean()
    lo = np.full(len(y), np.nan)
    by_class = []
    for c, tr, te in lfolds:
        p, _ = fit_predict(model, X, y, tr, te, w)
        lo[te] = p
        by_class.append(dict(features=fname, model=mname, held_out_class=c, n=len(te), **metrics(y[te], p)))
    ok = ~np.isnan(lo)
    for k, v in metrics(y[ok], lo[ok]).items():
        row[f'LOCO_{k}'] = v
    row['LOCO_classMAE_mean'] = float(np.mean([b['MAE'] for b in by_class]))
    if Xe is not None and len(ye):
        m = clone(model)
        try:
            m.fit(X, y, **({} if w is None else {('sample_weight' if not hasattr(m, 'steps') else f'{m.steps[-1][0]}__sample_weight'): w}))
        except TypeError:
            m.fit(X, y)
        pe = m.predict(Xe)
        for k, v in metrics(ye, pe).items():
            row[f'EXT77K_{k}'] = v
    else:
        pe = None
    cls_rows = []
    for c in sorted(set(classes)):
        k_ = classes == c
        cls_rows.append(dict(features=fname, model=mname, molecular_class=c, n=int(k_.sum()), **metrics(y[k_], oof[k_])))
    return row, by_class, cls_rows, oof, lo, pe


def selected_sets():
    only = os.environ.get('KP_SETS')
    return {k: v for k, v in FEATURE_SETS.items() if not only or k in only.split(';')}


def load_all():
    s = solid()
    sol = solution_extra()
    e = benchmark_77K()
    allm = pd.concat([s, sol, e], ignore_index=True)
    allm['ET1_exp_eV'] = allm.ET1_exp_eV if 'ET1_exp_eV' in allm else np.nan
    et1_med = s.ET1_exp_eV.median()
    need = {b for v in selected_sets().values() for b in v}
    B = blocks(allm.smiles.tolist(), et1_exp=allm.ET1_exp_eV.fillna(et1_med).values, need=need)
    return allm, B


def main():
    allm, B = load_all()
    pool = (allm.pool == 'RT solid').values
    ext = ((allm.pool == '77 K') & ~allm.in_RT_pool.fillna(False).astype(bool)).values
    P = allm[pool].reset_index(drop=True)
    y, groups, classes, tiers = P.log10_kp.values, P.smiles_protio.values, P.molecular_class.values, P.kp_tier.values
    folds, lfolds = cv_folds(groups), loco_folds(classes)
    jobs = []
    for fname, names in selected_sets().items():
        Xall = assemble(B, names)
        X = Xall[pool].reset_index(drop=True)
        keep = X.columns[X.std() > 0]
        X, Xe = X[keep], Xall[ext].reset_index(drop=True)[keep]
        for mname in MODEL_NAMES:
            if fname == 'Morgan fingerprint' and mname == 'Gaussian process':
                continue
            if mname == 'Mean baseline' and fname != 'Physics':
                continue
            jobs.append((fname, mname, X, Xe))
    print(f'{len(jobs)} feature/model combinations, {REPEATS} CV repeats', flush=True)
    res = Parallel(n_jobs=int(os.environ.get('KP_JOBS', 4)), verbose=0)(
        delayed(evaluate_combo)(f, m, X, y, groups, classes, tiers, folds, lfolds, Xe, allm[ext].log10_kp.values)
        for f, m, X, Xe in jobs)
    rows = pd.DataFrame([r[0] for r in res]).sort_values('CV_MAE')
    rows.to_csv(os.path.join(OUT, 'model_comparison.csv'), index=False)
    pd.DataFrame([b for r in res for b in r[1]]).to_csv(os.path.join(OUT, 'loco_by_class.csv'), index=False)
    pd.DataFrame([b for r in res for b in r[2]]).to_csv(os.path.join(OUT, 'cv_by_class.csv'), index=False)
    oof = P[['smiles', 'name', 'molecular_class', 'kp_tier', 'log10_kp']].copy()
    lo = oof.copy()
    for (f, m, _, _), r in zip(jobs, res):
        oof[f'{m} | {f}'] = r[3]
        lo[f'{m} | {f}'] = r[4]
    oof.to_csv(os.path.join(OUT, 'oof_cv.csv'), index=False)
    lo.to_csv(os.path.join(OUT, 'oof_loco.csv'), index=False)
    ex = allm[ext][['smiles', 'name', 'molecular_class', 'log10_kp', 'tddft_log10_kp']].reset_index(drop=True)
    for (f, m, _, _), r in zip(jobs, res):
        if r[5] is not None:
            ex[f'{m} | {f}'] = r[5]
    ex.to_csv(os.path.join(OUT, 'external_77K_predictions.csv'), index=False)
    cols = ['features', 'model', 'CV_MAE', 'CV_MAE_sd', 'CV_R2', 'CV_Spearman', 'CVmeasured_MAE', 'LOCO_MAE', 'LOCO_R2',
            'LOCO_Spearman', 'EXT77K_MAE', 'EXT77K_Spearman']
    pd.set_option('display.width', 250)
    print(rows[cols].round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
