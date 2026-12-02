#!/usr/bin/env python3
"""
Starter pipeline for predicting the phosphorescence radiative rate constant (kp)
of organic emitters from SMILES (plus optional computed descriptors).

Input CSV columns
-----------------
  smiles            required
  kp                kp in s^-1                                  (or)
  phi_p, tau_p      phosphorescence quantum yield (0-1) and lifetime in s;
                    kp is computed as phi_p / tau_p (assumes Φisc ≈ 1, see note)
  any other numeric columns listed with --extra-features are used as features
  (e.g. T1_eV, S1_eV, dEST_eV, SOC_S1T1_cm1, SOC_S0T1_cm1).

Note: Φp/τp equals kp only if intersystem crossing yield is ~1. If you have
Φisc, provide kp directly as Φp / (Φisc * τp).

Usage
-----
  python kp_pipeline.py train data.csv --out model.joblib
  python kp_pipeline.py train data.csv --extra-features T1_eV dEST_eV SOC_S1T1_cm1
  python kp_pipeline.py predict model.joblib new.csv --out predictions.csv
"""
import argparse
import functools
print = functools.partial(print, flush=True)  # noqa: A001  (progress visible in logs)
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

HEAVY_ATOMS = {"Br": 35, "I": 53, "Se": 34, "Te": 52, "S": 16, "P": 15, "Cl": 17}

# SMARTS for motifs relevant to spin-orbit coupling / El-Sayed rule
MOTIFS = {
    "aryl_carbonyl": "c[CX3](=O)",
    "ketone": "[#6][CX3](=O)[#6]",
    "imide": "[CX3](=O)[NX3][CX3](=O)",
    "aryl_sulfone": "c[SX4](=O)(=O)",
    "thiocarbonyl": "[#6]=S",
    "aromatic_N": "n",
    "pyridine_N": "[nX2]",
    "carbazole": "c1ccc2c(c1)[nX3]c1ccccc12",
    "triarylamine": "[NX3](c)(c)c",
    "aryl_halide_heavy": "c[Br,I]",
    "triazine": "c1ncncn1",
    "boron": "[B]",
    "phosphine_oxide": "[PX4](=O)",
}
MOTIF_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in MOTIFS.items()}

_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
_DESC = [(n, f) for n, f in Descriptors.descList]


def physics_features(mol):
    feats = {}
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    for el in HEAVY_ATOMS:
        feats[f"n_{el}"] = symbols.count(el)
    # Sum of Z^4 over atoms is a crude proxy for the heavy-atom effect on SOC
    z4 = sum(a.GetAtomicNum() ** 4 for a in mol.GetAtoms())
    feats["sum_Z4_log10"] = np.log10(z4) if z4 > 0 else 0.0
    feats["max_Z"] = max(a.GetAtomicNum() for a in mol.GetAtoms())
    for k, patt in MOTIF_PATTERNS.items():
        feats[f"motif_{k}"] = len(mol.GetSubstructMatches(patt))
    n_heavy = mol.GetNumHeavyAtoms()
    feats["frac_aromatic"] = sum(a.GetIsAromatic() for a in mol.GetAtoms()) / max(n_heavy, 1)
    feats["n_lone_pair_heteroatoms"] = sum(
        1 for a in mol.GetAtoms() if a.GetSymbol() in ("N", "O", "S") and a.GetTotalNumHs() == 0
    )
    return feats


def featurize(smiles_list):
    rows, ok = [], []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            ok.append(False)
            continue
        ok.append(True)
        f = {}
        for name, fn in _DESC:
            try:
                f[f"rd_{name}"] = fn(mol)
            except Exception:
                f[f"rd_{name}"] = np.nan
        f.update(physics_features(mol))
        fp = _morgan.GetCountFingerprintAsNumPy(mol)
        for i, v in enumerate(fp):
            f[f"mfp_{i}"] = v
        rows.append(f)
    X = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).astype(float)
    return X, np.array(ok)


def scaffold(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or smi
    except Exception:
        return smi


def load_target(df, target=None):
    if target:
        if target not in df.columns:
            sys.exit(f"Target column '{target}' not in CSV.")
        v = pd.to_numeric(df[target], errors="coerce")
        return np.log10(v.where(v > 0))
    if "kp" in df.columns:
        kp = pd.to_numeric(df["kp"], errors="coerce")
    elif {"phi_p", "tau_p"} <= set(df.columns):
        kp = pd.to_numeric(df["phi_p"], errors="coerce") / pd.to_numeric(df["tau_p"], errors="coerce")
    else:
        sys.exit("CSV needs a 'kp' column, or 'phi_p' and 'tau_p' columns.")
    return np.log10(kp.where(kp > 0))


def make_models(seed=0):
    models = {"mean_baseline": DummyRegressor(strategy="mean"),
              "random_forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                                     n_jobs=-1, random_state=seed)}
    try:
        from lightgbm import LGBMRegressor
        models["lightgbm"] = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                                           min_child_samples=5, subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.3, reg_lambda=1.0,
                                           random_state=seed, verbose=-1)
    except ImportError:
        pass
    return models


def prepare(df, extra_features, no_structure=False):
    X, ok = featurize(df["smiles"])
    df = df.loc[ok].reset_index(drop=True)
    if no_structure:
        X = pd.DataFrame(index=range(len(df)))
    for c in extra_features:
        X[f"x_{c}"] = pd.to_numeric(df[c], errors="coerce").values
    return df, X


def cmd_train(args):
    df = pd.read_csv(args.csv)
    if args.smiles_col != "smiles":
        df = df.rename(columns={args.smiles_col: "smiles"})
    if args.extra_features == ["ALL"]:
        skip = {"smiles", args.target, "kp", "phi_p", "tau_p", *args.exclude}
        args.extra_features = [c for c in df.columns if c not in skip
                               and pd.api.types.is_numeric_dtype(df[c])]
        print(f"Using {len(args.extra_features)} numeric CSV columns as extra features")
    missing = [c for c in args.extra_features if c not in df.columns]
    if missing:
        sys.exit(f"Extra feature columns not in CSV: {missing}")
    df["log10_kp"] = load_target(df, args.target)
    n0 = len(df)
    df = df.dropna(subset=["smiles", "log10_kp"]).reset_index(drop=True)
    df, X = prepare(df, args.extra_features, args.no_structure)
    y = df["log10_kp"].values
    print(f"Molecules: {len(df)} usable of {n0}")
    tname = args.target or "kp"
    print(f"Target: log10({tname})")
    print(f"log10(target): mean {y.mean():.2f}, std {y.std():.2f}, range [{y.min():.2f}, {y.max():.2f}]")

    # Fill NaNs with training medians (store for prediction); drop constant columns
    medians = X.median()
    X = X.fillna(medians)
    keep = X.columns[X.std() > 0]
    X = X[keep]
    medians = medians[keep]

    groups = df["smiles"].map(scaffold).values
    n_groups = len(set(groups))
    k = min(args.folds, n_groups)
    print(f"Scaffold groups: {n_groups}; {k}-fold scaffold CV, {args.repeats} repeat(s)\n")

    results = {}
    oof_store = {}
    for rep in range(args.repeats):
        # Shuffle group order between repeats so fold assignment changes
        rng = np.random.RandomState(rep)
        uniq = np.array(sorted(set(groups)))
        perm = dict(zip(uniq, rng.permutation(len(uniq))))
        g_codes = np.array([perm[g] for g in groups])
        for name, model in make_models(seed=rep).items():
            oof = np.zeros(len(y))
            for tr, te in GroupKFold(n_splits=k).split(X, y, g_codes):
                model.fit(X.iloc[tr], y[tr])
                oof[te] = model.predict(X.iloc[te])
            print(f"  repeat {rep + 1}: {name} done")
            results.setdefault(name, []).append((
                mean_absolute_error(y, oof),
                np.sqrt(mean_squared_error(y, oof)),
                r2_score(y, oof)))
            if rep == 0:
                oof_store[name] = oof

    print(f"{'model':<16}{'MAE (log)':>12}{'RMSE (log)':>12}{'R2':>9}")
    for name, vals in results.items():
        m = np.array(vals)
        mu, sd = m.mean(0), m.std(0)
        print(f"{name:<16}{mu[0]:>7.3f}±{sd[0]:.2f}{mu[1]:>7.3f}±{sd[1]:.2f}{mu[2]:>6.2f}±{sd[2]:.2f}")

    best = min((n for n in results if n != "mean_baseline"),
               key=lambda n: np.mean([v[0] for v in results[n]]))
    print(f"\nBest model by MAE: {best}. Refitting on all data.")
    final = make_models()[best].fit(X, y)

    if hasattr(final, "feature_importances_"):
        imp = pd.Series(final.feature_importances_, index=X.columns).sort_values(ascending=False)
        print("\nTop 15 features:")
        for f, v in imp.head(15).items():
            print(f"  {f:<32}{v:.4g}")

    pd.DataFrame({"smiles": df["smiles"], "scaffold": groups, "log10_kp": y,
                  "oof_pred": oof_store[best]}).to_csv(args.oof, index=False)
    joblib.dump({"model": final, "columns": list(X.columns), "medians": medians,
                 "extra_features": args.extra_features, "name": best,
                 "no_structure": args.no_structure, "target": args.target or "kp"}, args.out)
    print(f"\nSaved model to {args.out}; out-of-fold predictions to {args.oof}")


def cmd_predict(args):
    bundle = joblib.load(args.model)
    df = pd.read_csv(args.csv)
    if args.smiles_col != "smiles":
        df = df.rename(columns={args.smiles_col: "smiles"})
    df, X = prepare(df, bundle["extra_features"], bundle.get("no_structure", False))
    X = X.reindex(columns=bundle["columns"]).fillna(bundle["medians"])
    pred = bundle["model"].predict(X)
    t = bundle.get("target", "kp")
    df[f"pred_log10_{t}"] = pred
    df[f"pred_{t}"] = 10 ** pred
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} predictions to {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("csv")
    t.add_argument("--extra-features", nargs="*", default=[],
                   help="numeric CSV columns to use as features; 'ALL' uses every numeric column")
    t.add_argument("--target", default=None,
                   help="train on log10 of this column instead of kp (e.g. 'lifetime(ms)')")
    t.add_argument("--smiles-col", default="smiles")
    t.add_argument("--exclude", nargs="*", default=[],
                   help="columns never used as features with ALL (other experimental targets, IDs)")
    t.add_argument("--no-structure", action="store_true",
                   help="use only --extra-features (no RDKit/fingerprint features)")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--repeats", type=int, default=3)
    t.add_argument("--out", default="kp_model.joblib")
    t.add_argument("--oof", default="oof_predictions.csv")
    t.set_defaults(func=cmd_train)
    pr = sub.add_parser("predict")
    pr.add_argument("model")
    pr.add_argument("csv")
    pr.add_argument("--out", default="predictions.csv")
    pr.add_argument("--smiles-col", default="smiles")
    pr.set_defaults(func=cmd_predict)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
