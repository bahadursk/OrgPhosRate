"""Directed message-passing neural network (Chemprop v2) for kp, on the same splits as benchmark_models.py.

D-MPNN trained from scratch on log kp (the graph model of the benchmark, see model_selection.py).
CV: grouped 5-fold by protio skeleton, first 2 of the 10 repeats used for the other models; plus LOCO and the
77 K external set. Outputs: results/benchmark/mpnn_comparison.csv, mpnn_oof_cv.csv, mpnn_loco_by_class.csv.
"""
import logging
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings('ignore')
logging.getLogger('lightning').setLevel(logging.ERROR)
logging.getLogger('lightning.pytorch').setLevel(logging.ERROR)
torch.set_num_threads(int(os.environ.get('KP_TORCH_THREADS', 4)))
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from chemprop import data, featurizers, models, nn  # noqa: E402
from lightning import pytorch as pl  # noqa: E402

from benchmark_models import cv_folds, loco_folds, metrics, OUT  # noqa: E402
from features import protio_smiles  # noqa: E402
from model_selection import SELECTED_MPNN  # noqa: E402
from pools import benchmark_77K, solid  # noqa: E402

REPEATS = int(os.environ.get('KP_MPNN_REPEATS', 2))
EPOCHS = int(os.environ.get('KP_MPNN_EPOCHS', 60))
FEAT = featurizers.SimpleMoleculeMolGraphFeaturizer()


def trainer(epochs):
    return pl.Trainer(max_epochs=epochs, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                      accelerator=os.environ.get('KP_ACCELERATOR', 'cpu'), enable_model_summary=False, deterministic=False)


def build(n_tasks, scaler):
    mp = nn.BondMessagePassing(d_h=300, depth=3, dropout=0.1)
    ffn = nn.RegressionFFN(n_tasks=n_tasks, input_dim=mp.output_dim, hidden_dim=300, n_layers=1, dropout=0.1,
                           output_transform=nn.UnscaleTransform.from_standard_scaler(scaler))
    return models.MPNN(mp, nn.MeanAggregation(), ffn, batch_norm=False, metrics=[nn.metrics.MAE()])


def dataset(smiles, Y):
    dps = [data.MoleculeDatapoint.from_smi(s, y) for s, y in zip(smiles, Y)]
    return data.MoleculeDataset(dps, FEAT)


def predict(model, smiles):
    ds = dataset(smiles, np.zeros((len(smiles), 1)))
    out = trainer(1).predict(model, data.build_dataloader(ds, shuffle=False, batch_size=64, num_workers=0))
    return torch.cat(out).cpu().numpy()[:, 0]


def fit(smiles, y, seed):
    pl.seed_everything(seed, workers=True)
    ds = dataset(list(smiles), np.asarray(y, float).reshape(-1, 1))
    sc = ds.normalize_targets()
    m = build(1, sc)
    trainer(EPOCHS).fit(m, data.build_dataloader(ds, batch_size=32, num_workers=0, seed=seed))
    return m


def main():
    P = solid().reset_index(drop=True)
    e = benchmark_77K()
    e = e[~e.in_RT_pool].reset_index(drop=True)
    smiles = [protio_smiles(s) for s in P.smiles]
    y, groups, classes, tiers = P.log10_kp.values, P.smiles_protio.values, P.molecular_class.values, P.kp_tier.values
    ext_smi = [protio_smiles(s) for s in e.smiles]
    folds = cv_folds(groups, repeats=REPEATS)
    lfolds = loco_folds(classes)
    vname = SELECTED_MPNN[0]
    print('==', vname, flush=True)
    oof_tab = P[['smiles', 'name', 'molecular_class', 'kp_tier', 'log10_kp']].copy()
    oofs = []
    for r, rep in enumerate(folds):
        oof = np.zeros(len(y))
        for tr, te in rep:
            m = fit([smiles[i] for i in tr], y[tr], seed=r)
            oof[te] = predict(m, [smiles[i] for i in te])
        oofs.append(oof)
        print(f'  repeat {r}: MAE {np.mean(np.abs(oof - y)):.3f}', flush=True)
    per = pd.DataFrame([metrics(y, o) for o in oofs])
    meas = tiers == 'measured'
    row = dict(features='graph', model=vname, n=len(y))
    for k in ('MAE', 'RMSE', 'R2', 'Spearman'):
        row[f'CV_{k}'] = per[k].mean(); row[f'CV_{k}_sd'] = per[k].std()
        row[f'CVmeasured_{k}'] = np.mean([metrics(y[meas], o[meas])[k] for o in oofs])
    oof_tab[vname] = np.mean(oofs, 0)
    lo = np.full(len(y), np.nan)
    loco_rows = []
    for c, tr, te in lfolds:
        m = fit([smiles[i] for i in tr], y[tr], seed=0)
        lo[te] = predict(m, [smiles[i] for i in te])
        loco_rows.append(dict(features='graph', model=vname, held_out_class=c, n=len(te), **metrics(y[te], lo[te])))
    ok = ~np.isnan(lo)
    for k, v in metrics(y[ok], lo[ok]).items():
        row[f'LOCO_{k}'] = v
    row['LOCO_classMAE_mean'] = float(np.mean([b['MAE'] for b in loco_rows]))
    m = fit(smiles, y, seed=0)
    pe = predict(m, ext_smi)
    for k, v in metrics(e.log10_kp.values, pe).items():
        row[f'EXT77K_{k}'] = v
    print({k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    pd.DataFrame([row]).to_csv(os.path.join(OUT, 'mpnn_comparison.csv'), index=False)
    pd.DataFrame(loco_rows).to_csv(os.path.join(OUT, 'mpnn_loco_by_class.csv'), index=False)
    oof_tab.to_csv(os.path.join(OUT, 'mpnn_oof_cv.csv'), index=False)


if __name__ == '__main__':
    main()
