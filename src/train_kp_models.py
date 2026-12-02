"""Train, validate and save the released kp models (run benchmark_models.py first for the full comparison).

Released models (chosen by the lowest grouped-CV MAE in results/benchmark/model_comparison.csv):
  kp_model.joblib       Extra trees on physics descriptors + TADF kISC, fluorescence kr and RTP tau_p transfer
                        features + GFN2-xTB descriptors (needs tblite for new molecules)
  kp_model_fast.joblib  Extra trees on physics descriptors + TADF kISC transfer (RDKit only, no xTB)
Validation for both: grouped 5-fold CV by protio skeleton (10 repeats), leave-one-class-out (LOCO).
For the main model also: y-scrambling, learning curve, permutation importance on held-out folds.
"""
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore')
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from benchmark_models import cv_folds, loco_folds, make_models, metrics, run_cv  # noqa: E402
from feature_sets import FEATURE_SETS, assemble, blocks  # noqa: E402
from features import CLASS_SHORT  # noqa: E402
from pools import solid  # noqa: E402

OUT = os.path.join(D, '..', 'results')
MAIN = ('Extra trees', 'Physics + all transfer + xTB')
FAST = ('Extra trees', 'Physics + kISC')


def main():
    mol = solid().reset_index(drop=True)
    y, groups, cls = mol.log10_kp.values, mol.smiles_protio.values, mol.molecular_class.values
    B = blocks(mol.smiles.tolist(), need={'phys', 'kisc', 'kr', 'taup', 'xtb'})
    folds, lfolds = cv_folds(groups), loco_folds(cls)
    summary = {'n_structures': int(len(y)), 'n_groups': int(len(set(groups))),
               'n_classes': mol.molecular_class.value_counts().to_dict(),
               'kp_tier': mol.kp_tier.value_counts().to_dict(),
               'baseline_MAE': float(np.mean([metrics(y, o)['MAE'] for o in run_cv(make_models()['Mean baseline'], B['phys'], y, folds)[0]]))}
    out = mol[['smiles', 'name', 'molecular_class', 'kp_tier', 'source_ids', 'n_measurements', 'log10_kp', 'log10_kp_sd']].copy()
    for tag, (mname, fname) in (('main', MAIN), ('fast', FAST)):
        X = assemble(B, FEATURE_SETS[fname])
        X = X.loc[:, X.std() > 0]
        model = make_models(0)[mname]
        oofs, _ = run_cv(model, X, y, folds)
        per = pd.DataFrame([metrics(y, o) for o in oofs])
        lo = np.full(len(y), np.nan)
        by = {}
        for c, tr, te in lfolds:
            m = clone(model).fit(X.iloc[tr], y[tr])
            lo[te] = m.predict(X.iloc[te])
            by[c] = metrics(y[te], lo[te]) | {'n': int(len(te))}
        ok = ~np.isnan(lo)
        summary[tag] = {'model': mname, 'features': fname, 'n_features': int(X.shape[1]),
                        **{f'{k}_mean': float(per[k].mean()) for k in per}, **{f'{k}_sd': float(per[k].std()) for k in per},
                        'LOCO': by, 'LOCO_overall': metrics(y[ok], lo[ok]) | {'n': int(ok.sum())}}
        out[f'oof_{tag}'] = oofs.mean(0)
        out[f'loco_{tag}'] = lo
        final = clone(model).fit(X, y)
        joblib.dump({'model': final, 'columns': list(X.columns), 'features': fname, 'name': mname,
                     'blocks': FEATURE_SETS[fname], 'train_log10_kp_range': [float(y.min()), float(y.max())]},
                    os.path.join(OUT, 'kp_model.joblib' if tag == 'main' else 'kp_model_fast.joblib'), compress=3)
        if tag == 'main':
            Xm, model_m = X, model
            pd.concat([mol[['smiles', 'name', 'molecular_class']], X], axis=1).to_csv(os.path.join(OUT, 'features_used.csv'), index=False)
        print(tag, {k: round(v, 3) for k, v in summary[tag].items() if isinstance(v, float)}, 'LOCO', summary[tag]['LOCO_overall'], flush=True)

    # per-class CV error of the main model (bias shows systematic under/over-prediction)
    summary['main_cv_by_class'] = {c: metrics(y[cls == c], out.oof_main.values[cls == c]) | {'n': int((cls == c).sum())}
                                   for c in sorted(set(cls))}
    # y-scrambling
    scr = []
    for r in range(20):
        ys = np.random.RandomState(100 + r).permutation(y)
        o, _ = run_cv(model_m, Xm, ys, cv_folds(groups, repeats=1))
        scr.append(metrics(ys, o[0])['MAE'])
    real = summary['main']['MAE_mean']
    summary['y_scrambling'] = {'real_MAE': real, 'scrambled_MAE_mean': float(np.mean(scr)), 'scrambled_MAE_min': float(np.min(scr)),
                               'p_value': float((np.sum(np.array(scr) <= real) + 1) / (len(scr) + 1))}
    # learning curve: 20 % of skeletons held out, a fraction of the rest used for training
    rng = np.random.RandomState(0)
    uniq = np.array(sorted(set(groups)))
    lc = []
    for frac in (0.3, 0.45, 0.6, 0.75, 1.0):
        errs, ntr = [], []
        for r in range(20):
            te_g = set(rng.choice(uniq, size=int(round(0.2 * len(uniq))), replace=False))
            rest = np.array([g for g in uniq if g not in te_g])
            keep = set(rng.choice(rest, size=max(5, int(round(frac * len(rest)))), replace=False))
            te = np.array([g in te_g for g in groups]); tr = np.array([g in keep for g in groups])
            m = clone(model_m).set_params(random_state=r).fit(Xm[tr], y[tr])
            errs.append(mean_absolute_error(y[te], m.predict(Xm[te]))); ntr.append(int(tr.sum()))
        lc.append(dict(train_fraction=frac, n_train_mean=float(np.mean(ntr)), MAE_mean=float(np.mean(errs)), MAE_sd=float(np.std(errs))))
    summary['learning_curve'] = lc
    # permutation importance on held-out folds (one CV repeat)
    imps = []
    for tr, te in folds[0]:
        m = clone(model_m).fit(Xm.iloc[tr], y[tr])
        pi = permutation_importance(m, Xm.iloc[te], y[te], n_repeats=20, random_state=0, scoring='neg_mean_absolute_error')
        imps.append(pi.importances_mean)
    imp = pd.DataFrame({'importance_MAE': np.mean(imps, 0), 'sd_over_folds': np.std(imps, 0)}, index=Xm.columns)
    imp.sort_values('importance_MAE', ascending=False).to_csv(os.path.join(OUT, 'permutation_importance.csv'))
    out['class_short'] = out.molecular_class.map(CLASS_SHORT)
    out.to_csv(os.path.join(OUT, 'oof_predictions.csv'), index=False)
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ('y_scrambling', 'learning_curve')}, indent=1))


if __name__ == '__main__':
    main()
