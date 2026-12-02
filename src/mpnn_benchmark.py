"""Message-passing neural networks (Chemprop v2) for kp, on the same splits as benchmark_models.py.

Variants (the first and third are the two graph models compared in the paper, see model_selection.py; the other two
are exploratory, run only when named with KP_MPNN_ONLY=physics or =multitask, and written to results/benchmark/exploratory/)
  MPNN (scratch)                directed-bond MPNN trained on kp only
  MPNN + physics descriptors    the same, with the scaled physics descriptors concatenated to the readout
  MPNN pretrained (TADF/fluor.) encoder pretrained on ~6k molecules with log kISC, log kr(TADF) and
                                log kr(fluorescence) (multitask, missing labels masked), then fine-tuned on kp
  MPNN multitask kp + tau_p     joint training on log kp and log tau_p (205 RTP lifetimes; pool molecules removed)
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
from sklearn.preprocessing import StandardScaler  # noqa: E402

from benchmark_models import cv_folds, loco_folds, metrics, OUT  # noqa: E402
from features import featurize, protio_smiles  # noqa: E402
from model_selection import SELECTED_MPNN  # noqa: E402
from pools import benchmark_77K, solid, solution_extra  # noqa: E402

AUX = os.environ.get('KP_AUX_DATA', os.path.join(D, '..', '..', 'kp_model', 'data', 'model_ready'))
REPEATS = int(os.environ.get('KP_MPNN_REPEATS', 2))
EPOCHS = int(os.environ.get('KP_MPNN_EPOCHS', 60))
FEAT = featurizers.SimpleMoleculeMolGraphFeaturizer()
PRE_PATH = os.path.join(D, '..', 'results', 'mpnn_pretrained_TADF_fluor.pt')


def trainer(epochs):
    return pl.Trainer(max_epochs=epochs, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                      accelerator=os.environ.get('KP_ACCELERATOR', 'cpu'), enable_model_summary=False, deterministic=False)


def build(n_tasks, scaler, d_xd=0, mp=None):
    mp = mp or nn.BondMessagePassing(d_h=300, depth=3, dropout=0.1)
    ffn = nn.RegressionFFN(n_tasks=n_tasks, input_dim=mp.output_dim + d_xd, hidden_dim=300, n_layers=1, dropout=0.1,
                           output_transform=nn.UnscaleTransform.from_standard_scaler(scaler))
    return models.MPNN(mp, nn.MeanAggregation(), ffn, batch_norm=False, metrics=[nn.metrics.MAE()])


def dataset(smiles, Y, xd=None):
    dps = [data.MoleculeDatapoint.from_smi(s, y, x_d=None if xd is None else xd[i]) for i, (s, y) in enumerate(zip(smiles, Y))]
    return data.MoleculeDataset(dps, FEAT)


def predict(model, smiles, xd=None, n_tasks=1):
    ds = dataset(smiles, np.zeros((len(smiles), n_tasks)), xd)
    out = trainer(1).predict(model, data.build_dataloader(ds, shuffle=False, batch_size=64, num_workers=0))
    return torch.cat(out).cpu().numpy()[:, 0]


def pretrain(seed=0, epochs=int(os.environ.get('KP_PRETRAIN_EPOCHS', 12))):
    if os.path.exists(PRE_PATH):
        return torch.load(PRE_PATH, weights_only=False)
    t = {}
    for f, c in (('kISC.csv', 'kISC'), ('kr_TADF.csv', 'kr_TADF'), ('kr_fluor.csv', 'kr_fluor')):
        x = pd.read_csv(os.path.join(AUX, f))
        x = x[x[c] > 0]
        t[c] = pd.Series(np.log10(x[c].values), index=x.smiles.values).groupby(level=0).median()
    T = pd.DataFrame(t)
    from rdkit import Chem
    T = T[[Chem.MolFromSmiles(s) is not None for s in T.index]]
    print(f'pretraining on {len(T)} molecules, tasks {list(T.columns)}', flush=True)
    pl.seed_everything(seed, workers=True)
    ds = dataset(T.index.tolist(), T.values)
    sc = ds.normalize_targets()
    m = build(T.shape[1], sc)
    trainer(epochs).fit(m, data.build_dataloader(ds, batch_size=128, num_workers=0, seed=seed))
    state = m.message_passing.state_dict()
    torch.save(state, PRE_PATH)
    return state


def fit(smiles, y, variant, seed, xd=None, aux=None):
    pl.seed_everything(seed, workers=True)
    Y = np.asarray(y, float).reshape(-1, 1)
    S = list(smiles)
    n_tasks = 1
    if variant == 'multitask':
        A = aux  # DataFrame smiles, log10_tau_p
        Y = np.hstack([Y, np.full((len(Y), 1), np.nan)])
        S = S + A.smiles.tolist()
        Y = np.vstack([Y, np.column_stack([np.full(len(A), np.nan), A.log10_tau_p.values])])
        n_tasks = 2
    ds = dataset(S, Y, xd)
    sc = ds.normalize_targets()
    d_xd = 0
    if xd is not None:
        d_xd = xd.shape[1]
    mp = None
    if variant == 'pretrained':
        mp = nn.BondMessagePassing(d_h=300, depth=3, dropout=0.1)
        mp.load_state_dict(PRETRAINED)
    m = build(n_tasks, sc, d_xd, mp)
    trainer(EPOCHS).fit(m, data.build_dataloader(ds, batch_size=32, num_workers=0, seed=seed))
    return m, n_tasks


PRETRAINED = None


def main():
    global PRETRAINED
    P = solid().reset_index(drop=True)
    sol = solution_extra()
    e = benchmark_77K()
    e = e[~e.in_RT_pool].reset_index(drop=True)
    smiles = [protio_smiles(s) for s in P.smiles]
    y, groups, classes, tiers = P.log10_kp.values, P.smiles_protio.values, P.molecular_class.values, P.kp_tier.values
    ext_smi = [protio_smiles(s) for s in e.smiles]
    phys = featurize(P.smiles.tolist() + e.smiles.tolist())
    phys = phys.loc[:, phys.std() > 0]
    tau = pd.read_csv(os.path.join(AUX, 'tau_p_RTP.csv'))
    tau = tau[tau.tau_p_s > 0].copy()
    tau['smiles'] = [protio_smiles(s) for s in tau.smiles]
    excl = set(P.smiles_protio) | set(sol.smiles_protio) | set(benchmark_77K().smiles_protio)
    tau = tau[~tau.smiles.isin(excl)]
    tau['log10_tau_p'] = np.log10(tau.tau_p_s)
    only = os.environ.get('KP_MPNN_ONLY')
    if not only or 'pretrained' in only:
        PRETRAINED = pretrain()
    folds = cv_folds(groups, repeats=REPEATS)
    lfolds = loco_folds(classes)
    variants = {'MPNN (scratch)': ('scratch', False), 'MPNN + physics descriptors': ('scratch', True),
                'MPNN pretrained (TADF kISC/kr + fluorescence kr)': ('pretrained', False),
                'MPNN multitask kp + tau_p': ('multitask', False)}
    if not only:
        variants = {k: v for k, v in variants.items() if k in SELECTED_MPNN}
    rows, loco_rows = [], []
    oof_tab = P[['smiles', 'name', 'molecular_class', 'kp_tier', 'log10_kp']].copy()
    for vname, (kind, use_x) in variants.items():
        if only and only not in vname:
            continue
        print('==', vname, flush=True)

        def xd_for(idx, ext=False):
            if not use_x:
                return None
            sc = StandardScaler().fit(phys.iloc[:len(P)].iloc[train_idx_holder[0]])
            base = phys.iloc[len(P):] if ext else phys.iloc[:len(P)].iloc[idx]
            return sc.transform(base).astype(np.float32)
        train_idx_holder = [None]
        oofs = []
        for r, rep in enumerate(folds):
            oof = np.zeros(len(y))
            for tr, te in rep:
                train_idx_holder[0] = tr
                m, nt = fit([smiles[i] for i in tr], y[tr], kind, seed=r, xd=xd_for(tr), aux=tau)
                oof[te] = predict(m, [smiles[i] for i in te], xd_for(te), nt)
            oofs.append(oof)
            print(f'  repeat {r}: MAE {np.mean(np.abs(oof - y)):.3f}', flush=True)
        per = pd.DataFrame([metrics(y, o) for o in oofs])
        meas = tiers == 'measured'
        row = dict(features='graph' + (' + physics' if use_x else ''), model=vname, n=len(y))
        for k in ('MAE', 'RMSE', 'R2', 'Spearman'):
            row[f'CV_{k}'] = per[k].mean(); row[f'CV_{k}_sd'] = per[k].std()
            row[f'CVmeasured_{k}'] = np.mean([metrics(y[meas], o[meas])[k] for o in oofs])
        oof_tab[vname] = np.mean(oofs, 0)
        lo = np.full(len(y), np.nan)
        for c, tr, te in lfolds:
            train_idx_holder[0] = tr
            m, nt = fit([smiles[i] for i in tr], y[tr], kind, seed=0, xd=xd_for(tr), aux=tau)
            lo[te] = predict(m, [smiles[i] for i in te], xd_for(te), nt)
            loco_rows.append(dict(features=row['features'], model=vname, held_out_class=c, n=len(te), **metrics(y[te], lo[te])))
        ok = ~np.isnan(lo)
        for k, v in metrics(y[ok], lo[ok]).items():
            row[f'LOCO_{k}'] = v
        row['LOCO_classMAE_mean'] = float(np.mean([b['MAE'] for b in loco_rows if b['model'] == vname]))
        train_idx_holder[0] = np.arange(len(y))
        m, nt = fit(smiles, y, kind, seed=0, xd=xd_for(np.arange(len(y))), aux=tau)
        pe = predict(m, ext_smi, xd_for(None, ext=True), nt)
        for k, v in metrics(e.log10_kp.values, pe).items():
            row[f'EXT77K_{k}'] = v
        rows.append(row)
        print({k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
        tag = f'_{only}' if only else ''
        out = OUT if all(r['model'] in SELECTED_MPNN for r in rows) else os.path.join(OUT, 'exploratory')
        os.makedirs(out, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, f'mpnn_comparison{tag}.csv'), index=False)
        pd.DataFrame(loco_rows).to_csv(os.path.join(out, f'mpnn_loco_by_class{tag}.csv'), index=False)
        oof_tab.to_csv(os.path.join(out, f'mpnn_oof_cv{tag}.csv'), index=False)


if __name__ == '__main__':
    main()
