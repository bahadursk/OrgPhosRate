"""Predict the phosphorescence rate constant kp (s^-1) of organic molecules.

Examples (run from the OrgPhosRate folder):

    python src/predict.py "O=C(c1ccccc1)c1ccccc1"
    python src/predict.py "c1ccc2ccccc2c1" "O=C(c1ccccc1)c1ccccc1" -o my_predictions.csv
    python src/predict.py -i examples/predict_example.csv -o my_predictions.csv
    python src/predict.py -i my_molecules.csv --smiles-col SMILES
    python src/predict.py -i examples/predict_example.csv --model fast

Models
  main (default)  results/kp_model.joblib. Extra trees on physics descriptors, three transfer features
                  (TADF kISC, fluorescence kr, RTP tau_p) and GFN2-xTB descriptors. Needs the tblite package;
                  xTB takes seconds to a few minutes per molecule, and results are cached in
                  data/computed/xtb_features.csv. If xTB fails for a molecule, the fast model is used for it
                  and the row is flagged.
  fast            results/kp_model_fast.joblib. Physics descriptors + TADF kISC transfer (RDKit only).

Output columns
  smiles, valid, molecular_class, pred_log10_kp, pred_kp_s-1, model_used, in_training_set,
  training_log10_kp (measured value when the molecule is in the training set), max_tanimoto_to_training,
  nearest_training_molecule, domain_warning (empty = no warning).
"""
import argparse
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

warnings.filterwarnings('ignore')
RDLogger.DisableLog('rdApp.*')

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(D, '..')
sys.path.insert(0, D)
from feature_sets import assemble, blocks  # noqa: E402
from features import featurize, molecular_class, protio_smiles  # noqa: E402

MODELS = {'main': 'kp_model.joblib', 'fast': 'kp_model_fast.joblib'}
SIM_CUTOFF = 0.35         # Morgan r=2 Tanimoto below this = no close training neighbour
MIN_CLASS = 5             # classes with fewer training molecules than this get a warning
_fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def clean_smiles(s):
    """Return canonical SMILES, or None if RDKit cannot read it."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = str(s).strip()
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


def load_training():
    """Training molecules for the applicability-domain checks, or None when data/ is not available."""
    path = os.path.join(ROOT, 'data', 'training_molecules.csv')
    if not os.path.exists(path):
        return None, set(), None
    t = pd.read_csv(path)
    t['fp'] = [_fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in t.smiles_protio]
    elements = {a.GetSymbol() for s in t.smiles for a in Chem.MolFromSmiles(s).GetAtoms()}
    feats = featurize(t.smiles.tolist())
    return t, elements, feats


def domain_warnings(smi, cls, feat_row, train, train_elements, train_feats, max_sim):
    m = Chem.MolFromSmiles(smi)
    w = []
    if len(Chem.GetMolFrags(m)) > 1:
        w.append('several fragments (salt/mixture?): model was trained on single neutral molecules')
    if any(a.GetFormalCharge() != 0 for a in m.GetAtoms()):
        w.append('charged atoms (not in training set)')
    if train is None:
        if cls.startswith('Ketones'):
            w.append('n-pi* carbonyl: ketones and aldehydes are underpredicted on average')
        return w
    new_el = sorted({a.GetSymbol() for a in m.GetAtoms()} - train_elements - {'H'})
    if new_el:
        w.append('elements not in training set: ' + ', '.join(new_el))
    n_cls = int((train.molecular_class == cls).sum())
    if n_cls < MIN_CLASS:
        w.append(f'molecular class "{cls}" has only {n_cls} training molecules')
    if cls.startswith('Ketones'):
        w.append('n-pi* carbonyl: kp of 10^2-10^4 s-1 is possible; trees cannot predict above the training maximum '
                 f'(log kp {train.log10_kp.max():.1f}) and ketones are underpredicted on average')
    if max_sim < SIM_CUTOFF:
        w.append(f'no close training neighbour (max Tanimoto {max_sim:.2f} < {SIM_CUTOFF})')
    for col, label in [('heavy_atoms', 'molecule size'), ('pi_core_atoms', 'pi-core size')]:
        lo, hi = train_feats[col].min(), train_feats[col].max()
        if not lo <= feat_row[col] <= hi:
            w.append(f'{label} outside training range ({int(feat_row[col])} vs {int(lo)}-{int(hi)} atoms)')
    return w


def model_predict(bundle, smiles):
    """Predictions and a boolean 'ok' (False where a feature, e.g. xTB, could not be computed)."""
    B = blocks(list(smiles), need=set(bundle['blocks']))
    X = assemble(B, bundle['blocks'])
    ok = X.reindex(columns=bundle['columns']).notna().all(axis=1).values
    X = X.reindex(columns=bundle['columns']).fillna(0)
    return bundle['model'].predict(X), ok


def run(df, smiles_col, model_key):
    bundle = joblib.load(os.path.join(ROOT, 'results', MODELS[model_key]))
    fast = joblib.load(os.path.join(ROOT, 'results', MODELS['fast']))
    train, train_elements, train_feats = load_training()
    if train is None:
        print('Note: training data (data/training_molecules.csv) not found; nearest-neighbour and '
              'training-range checks are skipped.', file=sys.stderr)
    train_set = set(train.smiles_protio) if train is not None else set()
    train_kp = dict(zip(train.smiles_protio, train.log10_kp)) if train is not None else {}

    out = pd.DataFrame({'smiles': df[smiles_col].astype(str).str.strip()})
    canon = [clean_smiles(s) for s in df[smiles_col]]
    out['valid'] = [c is not None for c in canon]
    for c in ('molecular_class', 'model_used', 'nearest_training_molecule', 'domain_warning'):
        out[c] = ''
    for c in ('pred_log10_kp', 'pred_kp_s-1', 'training_log10_kp', 'max_tanimoto_to_training'):
        out[c] = np.nan
    out['in_training_set'] = False
    out.loc[~out.valid, 'domain_warning'] = 'invalid SMILES: could not be read by RDKit'

    ok = out.index[out.valid]
    if len(ok):
        smis = [canon[i] for i in ok]
        feats = featurize(smis)
        pred, good = model_predict(bundle, smis)
        used = np.array([model_key] * len(smis), dtype=object)
        if not good.all():
            pf, _ = model_predict(fast, smis)
            pred = np.where(good, pred, pf)
            used[~good] = 'fast (xTB failed)'
        for j, i in enumerate(ok):
            p = protio_smiles(smis[j])
            cls = molecular_class(smis[j])
            if train is not None:
                sims = DataStructs.BulkTanimotoSimilarity(_fpgen.GetFingerprint(Chem.MolFromSmiles(p)), list(train.fp))
                k = int(np.argmax(sims))
                max_sim = sims[k]
            else:
                k, max_sim = None, np.nan
            w = domain_warnings(smis[j], cls, feats.iloc[j], train, train_elements, train_feats, max_sim)
            if not good[j]:
                w.append('xTB descriptors could not be computed; fast model used')
            out.loc[i, 'molecular_class'] = cls
            out.loc[i, 'model_used'] = used[j]
            out.loc[i, 'pred_log10_kp'] = round(float(pred[j]), 3)
            out.loc[i, 'pred_kp_s-1'] = float(f'{10 ** pred[j]:.3g}')
            out.loc[i, 'in_training_set'] = p in train_set
            out.loc[i, 'training_log10_kp'] = round(train_kp[p], 3) if p in train_set else np.nan
            if k is not None:
                out.loc[i, 'max_tanimoto_to_training'] = round(max_sim, 3)
                out.loc[i, 'nearest_training_molecule'] = train.name.iloc[k]
            out.loc[i, 'domain_warning'] = '; '.join(w)
    extra = [c for c in df.columns if c != smiles_col and c not in out.columns]
    return pd.concat([out, df[extra].reset_index(drop=True)], axis=1)


def main():
    ap = argparse.ArgumentParser(
        description='Predict phosphorescence rate constant kp (s^-1) from SMILES.',
        epilog='Example: python src/predict.py -i examples/predict_example.csv -o predictions.csv')
    ap.add_argument('smiles', nargs='*', help='one or more SMILES (put each in "quotes")')
    ap.add_argument('-i', '--input', help='input CSV file with a SMILES column')
    ap.add_argument('--smiles-col', default='smiles', help='name of the SMILES column (default: smiles)')
    ap.add_argument('-o', '--output', default='kp_predictions.csv', help='output CSV (default: kp_predictions.csv)')
    ap.add_argument('--model', choices=list(MODELS), default='main',
                    help='main = descriptors + transfer + xTB (default); fast = RDKit descriptors + kISC transfer only')
    a = ap.parse_args()

    if a.input:
        df = pd.read_csv(a.input)
        if a.smiles_col not in df.columns:
            sys.exit(f'Error: column "{a.smiles_col}" not found in {a.input}. '
                     f'Columns: {", ".join(df.columns)}. Use --smiles-col to choose one.')
        if a.smiles:
            df = pd.concat([df, pd.DataFrame({a.smiles_col: a.smiles})], ignore_index=True)
    elif a.smiles:
        df = pd.DataFrame({a.smiles_col: a.smiles})
    else:
        ap.error('give SMILES on the command line or an input CSV with -i')

    res = run(df, a.smiles_col, a.model)
    res.to_csv(a.output, index=False)
    with pd.option_context('display.max_colwidth', 45, 'display.width', 160):
        print(res[['smiles', 'valid', 'molecular_class', 'pred_log10_kp', 'pred_kp_s-1', 'in_training_set']].to_string(index=False))
    n_bad = int((~res.valid).sum())
    n_warn = int((res.valid & res.domain_warning.ne('')).sum())
    print(f'\nSaved {len(res)} rows to {a.output}. Invalid SMILES: {n_bad}. '
          f'Rows with a domain warning: {n_warn} (see the domain_warning column).')


if __name__ == '__main__':
    main()
