"""Cheap quantum-chemical descriptors from GFN2-xTB (tblite), cached in data/computed/xtb_features.csv.

Per protio skeleton (largest fragment): RDKit ETKDG conformer -> MMFF/UFF pre-optimisation -> GFN2-xTB S0
optimisation (ASE BFGS, fmax 0.05 eV/A, <= 300 steps) -> vertical triplet (UHF, 2 unpaired electrons)
single point -> T1 optimisation. Descriptors:
  xtb_ET1_vert_eV   vertical Delta-SCF triplet energy at the S0 geometry
  xtb_ET1_adia_eV   adiabatic T1 - S0 energy
  xtb_T1_reorg_eV   ET1_vert - ET1_adia (triplet relaxation, related to knr/emission shift)
  xtb_gap_eV        S0 HOMO-LUMO gap
  xtb_dipole_D      S0 dipole moment
  xtb_dq_heavy      sum |q(T1) - q(S0)| on atoms with Z > 10 plus carbonyl O (where the triplet sits)
  xtb_dq_max        largest single-atom |q(T1) - q(S0)|
Spin-orbit coupling is NOT available from xTB; that would need TD-DFT with SOC (not run here).
Usage: python xtb_features.py [smiles.csv ...]   (adds any missing skeletons to the cache)
"""
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')
D = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(D, '..', 'data', 'computed', 'xtb_features.csv')
HARTREE_EV = 27.211386
CARBONYL_O = Chem.MolFromSmarts('[CX3]=[OX1]')


def geometry(smi, seed=7):
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    p = AllChem.ETKDGv3(); p.randomSeed = seed
    if AllChem.EmbedMolecule(m, p) != 0:
        p.useRandomCoords = True
        if AllChem.EmbedMolecule(m, p) != 0:
            raise RuntimeError('embedding failed')
    if AllChem.MMFFHasAllMoleculeParams(m):
        AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    else:
        AllChem.UFFOptimizeMolecule(m, maxIters=2000)
    return m


def run(smi):
    from ase import Atoms
    from ase.optimize import BFGS
    from tblite.ase import TBLite
    from tblite.interface import Calculator
    t0 = time.time()
    try:
        m = geometry(smi)
        z = [a.GetAtomicNum() for a in m.GetAtoms()]
        at = Atoms(numbers=z, positions=m.GetConformer().GetPositions())
        at.calc = TBLite(method='GFN2-xTB', verbosity=0)
        BFGS(at, logfile=None).run(fmax=0.05, steps=300)
        pos_b = at.get_positions() / 0.52917721

        def sp(uhf, pos):
            c = Calculator('GFN2-xTB', np.array(z), pos, uhf=uhf)
            c.set('verbosity', 0)
            return c.singlepoint()
        s0 = sp(0, pos_b)
        t1v = sp(2, pos_b)
        e0 = s0.get('energy')
        occ, eps = s0.get('orbital-occupations'), s0.get('orbital-energies')
        homo = eps[occ > 1e-3].max(); lumo = eps[occ < 1e-3].min()
        q0, q1 = s0.get('charges'), t1v.get('charges')
        heavy = [i for i, a in enumerate(z) if a > 10]
        heavy += [j for _, j in m.GetSubstructMatches(CARBONYL_O)]
        dq = np.abs(q1 - q0)
        at2 = Atoms(numbers=z, positions=at.get_positions())
        at2.calc = TBLite(method='GFN2-xTB', multiplicity=3, verbosity=0)
        BFGS(at2, logfile=None).run(fmax=0.05, steps=300)
        e1a = at2.get_potential_energy() / HARTREE_EV  # ASE energies are in eV
        return dict(smiles_protio=smi, xtb_ET1_vert_eV=(t1v.get('energy') - e0) * HARTREE_EV,
                    xtb_ET1_adia_eV=(e1a - e0) * HARTREE_EV,
                    xtb_gap_eV=(lumo - homo) * HARTREE_EV,
                    xtb_dipole_D=float(np.linalg.norm(s0.get('dipole')) * 2.541746),
                    xtb_dq_heavy=float(dq[sorted(set(heavy))].sum()) if heavy else 0.0,
                    xtb_dq_max=float(dq.max()), xtb_seconds=time.time() - t0, xtb_status='ok')
    except Exception as e:  # noqa: BLE001
        return dict(smiles_protio=smi, xtb_status=f'failed: {e}', xtb_seconds=time.time() - t0)


def largest_fragment_protio(smi):
    m = Chem.MolFromSmiles(smi)
    for a in m.GetAtoms():
        a.SetIsotope(0)
    m = Chem.RemoveHs(m)
    m = max(Chem.GetMolFrags(m, asMols=True), key=lambda x: x.GetNumHeavyAtoms())
    return Chem.MolToSmiles(m)


def compute(smiles, procs=int(os.environ.get('KP_XTB_PROCS', 4))):
    have = pd.read_csv(CACHE) if os.path.exists(CACHE) else pd.DataFrame(columns=['smiles_protio'])
    todo = sorted(set(largest_fragment_protio(s) for s in smiles) - set(have.smiles_protio))
    todo.sort(key=lambda s: -Chem.MolFromSmiles(s).GetNumHeavyAtoms())  # biggest first
    if todo:
        print(f'xTB: {len(todo)} new skeletons', flush=True)
        out = []
        with Pool(procs) as p:
            for i, r in enumerate(p.imap_unordered(run, todo)):
                out.append(r)
                print(i + 1, r['xtb_status'], f"{r['xtb_seconds']:.0f}s", r['smiles_protio'][:60], flush=True)
                pd.concat([have, pd.DataFrame(out)]).to_csv(CACHE, index=False)
        have = pd.concat([have, pd.DataFrame(out)], ignore_index=True)
    return have


def lookup(smiles):
    """xTB descriptors for a list of SMILES (computes missing ones)."""
    have = compute(smiles)
    have = have.set_index('smiles_protio')
    cols = [c for c in have.columns if c.startswith('xtb_') and c not in ('xtb_seconds', 'xtb_status')]
    return pd.DataFrame([have.loc[largest_fragment_protio(s), cols] for s in smiles]).reset_index(drop=True).astype(float)


if __name__ == '__main__':
    files = sys.argv[1:] or [os.path.join(D, '..', 'data', 'orgphosrate_kp_dataset.csv'),
                             os.path.join(D, '..', 'data', 'external', 'kp_77K_benchmark.csv')]
    smi = []
    for f in files:
        t = pd.read_csv(f)
        col = 'canonical_smiles' if 'canonical_smiles' in t else 'smiles'
        smi += t[col].dropna().tolist()
    if 'kp_77K_benchmark' in ' '.join(files):
        pass
    compute(smi)
