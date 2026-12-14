"""Write the source data of every manuscript figure as plain CSV/JSON files (figure_data/).

The files can be used to redraw or restyle the figures without retraining any model.
  python export_figure_data.py [--out ../figure_data]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

D = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(D, '..', 'results')
RB = os.path.join(R, 'benchmark')
DATA = os.path.join(D, '..', 'data')
sys.path.insert(0, D)
from features import CLASS_SHORT  # noqa: E402
from model_selection import BASELINE, COMMON_FEATURES, DESCRIPTOR_MODELS, DISPLAY, SELECTED_MPNN  # noqa: E402

# example emitters drawn in Figure 1 (label, name in data/training_molecules.csv)
EXAMPLES = [('chrysene', 'chrysene'), ('CZ-DBTBr', 'CZ-DBTBr, 9-(8-bromodibenzo[b,d]thiophen-2-yl)-9H-carbazole'),
            ('benzophenone', 'benzophenone')]
MAIN_CLS = ['Arylamines/N-donors', 'Sulfur (S)', 'Br/I/Se heavy atom', 'PAHs', 'Aza/oxa-heteroaromatics', 'Ketones/aldehydes']


def short(cls_long):
    return pd.Series(cls_long).map(CLASS_SHORT).fillna('other').values


def group(cls_long):
    s = short(cls_long)
    return np.where(pd.Series(s).isin(MAIN_CLS), s, 'Other classes')


def class_structures(mol, max_heavy=34):
    """One representative structure per class: closest to the class median log10 kp (measured tier and
    non-deuterated preferred, at most max_heavy heavy atoms)."""
    from rdkit import Chem
    m = mol.copy()
    m['class_short'] = short(m.molecular_class)
    m['nheavy'] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in m.smiles_protio]
    med = m.groupby('class_short').log10_kp.median().sort_values()
    out = []
    for c in med.index:
        g = m[(m.class_short == c) & (m.nheavy <= max_heavy)]
        if not len(g):
            g = m[m.class_short == c]
        prot = g[~g.deuterated.astype(bool)]
        g = prot if len(prot) else g
        meas = g[g.kp_tier == 'measured']
        g = meas if len(meas) else g
        r = g.iloc[(g.log10_kp - med[c]).abs().argsort().iloc[0]]
        out.append(dict(class_short=c, class_group=c if c in MAIN_CLS else 'Other classes', n_structures=int((m.class_short == c).sum()),
                        class_median_log10_kp=round(med[c], 4), name=r['name'], smiles=r.smiles_protio, log10_kp=round(r.log10_kp, 4)))
    return pd.DataFrame(out)


def main(out):
    os.makedirs(out, exist_ok=True)
    w = lambda df, name: df.to_csv(os.path.join(out, name), index=False)  # noqa: E731
    mol = pd.read_csv(os.path.join(DATA, 'training_molecules.csv'))
    rows = pd.read_csv(os.path.join(DATA, 'training_rows.csv'))
    summ = json.load(open(os.path.join(R, 'summary.json')))
    exts = json.load(open(os.path.join(R, 'external_summary.json')))

    # Figure 1 and TOC: the numbers printed in the boxes
    numbers = dict(papers=int(len(pd.read_csv(os.path.join(DATA, 'sources.csv')))), structures=summ['n_structures'],
                   skeletons=summ['n_groups'], classes=len(summ['n_classes']), models=len(DESCRIPTOR_MODELS) + len(SELECTED_MPNN),
                   external_molecules=exts['n'], cv_mae=round(summ['main']['MAE_mean'], 2),
                   n_desc=summ['main']['n_features'])
    json.dump(numbers, open(os.path.join(out, 'figure1_toc_numbers.json'), 'w'), indent=1)
    ex = []
    for label, name in EXAMPLES:
        r = mol[mol.name == name].iloc[0]
        ex.append(dict(label=label, name=name, smiles=r.smiles_protio, log10_kp=round(r.log10_kp, 3),
                       class_group=group([r.molecular_class])[0]))
    w(pd.DataFrame(ex), 'figure1_examples.csv')

    # Figure 2
    w(class_structures(mol), 'figure2_class_structures.csv')

    # Figure 3
    t = mol[['name', 'molecular_class', 'kp_tier', 'log10_kp']].copy()
    t.insert(2, 'class_short', short(t.molecular_class)); t.insert(3, 'class_group', group(t.molecular_class))
    w(t, 'figure3ab_training_structures.csv')
    r = rows[rows.used_for_target].dropna(subset=['ET1_exp_eV'])[['name', 'molecular_class', 'ET1_exp_eV', 'log10_kp']].copy()
    r.insert(2, 'class_group', group(r.molecular_class))
    w(r, 'figure3c_triplet_energy.csv')

    # Figure 4
    cmp_ = pd.read_csv(os.path.join(RB, 'model_comparison.csv'))
    hm = []
    for f in ('Morgan fingerprint', 'Physics'):
        for m in DESCRIPTOR_MODELS:
            s = cmp_[(cmp_.features == f) & (cmp_.model == m)]
            for test, col in (('CV', 'CV_MAE'), ('LOCO', 'LOCO_MAE'), ('77 K', 'EXT77K_MAE')):
                hm.append(dict(representation='physics' if f == 'Physics' else 'Morgan', model=m, test=test,
                               MAE=float(s[col].iloc[0]) if len(s) else np.nan))
    w(pd.DataFrame(hm), 'figure4a_heatmap.csv')
    mp = pd.read_csv(os.path.join(RB, 'mpnn_comparison.csv'))
    best = cmp_[(cmp_.features == COMMON_FEATURES) & cmp_.model.isin(DESCRIPTOR_MODELS)]
    tab = pd.concat([best, mp[mp.model.isin(SELECTED_MPNN)], cmp_[cmp_.model == BASELINE]], ignore_index=True)
    tab['display_name'] = [DISPLAY.get(m, m) for m in tab.model]
    w(tab[['model', 'display_name', 'features', 'CV_MAE', 'CV_MAE_sd', 'LOCO_MAE', 'EXT77K_MAE']], 'figure4b_models.csv')

    # Figure 5
    o = pd.read_csv(os.path.join(R, 'oof_predictions.csv'))
    p = o[['name', 'molecular_class', 'log10_kp', 'oof_main', 'loco_main']].rename(
        columns={'oof_main': 'pred_grouped_cv', 'loco_main': 'pred_leave_one_class_out'})
    p.insert(2, 'class_group', group(p.molecular_class))
    w(p, 'figure5_parity.csv')

    # Figure 6
    e = pd.read_csv(os.path.join(R, 'external_predictions.csv'))
    w(e[['name', 'molecular_class', 'log10_kp', 'pred_main', 'tddft_log10_kp']].rename(
        columns={'log10_kp': 'log10_kp_77K', 'pred_main': 'pred_released_model', 'tddft_log10_kp': 'tddft_log10_kp'}), 'figure6a_external_77K.csv')
    v = pd.read_csv(os.path.join(RB, 'data_variants.csv'))
    v = v[v.model == 'Extra trees'][['pool', 'n_train', 'CV_core_MAE', 'LOCO_solid_MAE', 'CV_ketones_MAE']]
    w(v.rename(columns={'CV_core_MAE': 'MAE_grouped_cv_measured', 'LOCO_solid_MAE': 'MAE_leave_one_class_out',
                        'CV_ketones_MAE': 'MAE_grouped_cv_ketones'}), 'figure6b_training_pools.csv')

    # Figure 7
    u = pd.read_csv(os.path.join(RB, 'uncertainty_oof.csv'))
    w(u[['name', 'molecular_class', 'log10_kp', 'Gaussian process CV pred', 'Gaussian process CV sigma',
         'Gaussian process LOCO pred', 'Gaussian process LOCO sigma']].rename(columns={
        'Gaussian process CV pred': 'gp_cv_pred', 'Gaussian process CV sigma': 'gp_cv_sigma',
        'Gaussian process LOCO pred': 'gp_loco_pred', 'Gaussian process LOCO sigma': 'gp_loco_sigma'}), 'figure7ab_uncertainty.csv')
    w(pd.DataFrame(summ['learning_curve']), 'figure7c_learning_curve.csv')

    # Figure S1
    cbc = pd.read_csv(os.path.join(RB, 'cv_by_class.csv'))
    cbc = cbc[(cbc.features == COMMON_FEATURES) & cbc.model.isin(DESCRIPTOR_MODELS)]
    cbc = cbc.assign(model_display=[DISPLAY.get(m, m) for m in cbc.model], class_short=short(cbc.molecular_class))
    w(cbc[['model', 'model_display', 'class_short', 'n', 'bias', 'MAE']], 'figureS1_class_bias.csv')
    print('figure data written to', os.path.abspath(out), sorted(os.listdir(out)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=os.path.join(D, '..', 'figure_data'))
    main(ap.parse_args().out)
