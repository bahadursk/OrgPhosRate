"""Compact, physics-informed descriptors for kp (T1->S0 radiative rate).

kp = (64 pi^4 nu^3 / 3h) |M_T1S0|^2 ; |M|^2 is borrowed from singlet states through SOC:
M ~ sum_n <Sn|H_SO|T1>/(E_Sn - E_T1) * mu_Sn-S0. Descriptors therefore target
(i) SOC strength: heavy atoms and where they sit, n-pi* centres (El-Sayed), lone-pair donors;
(ii) borrowed transition dipole: size of the pi system, donor/acceptor (CT) character;
(iii) energy: nu^3 via T1 energy (experimental lambda_p, optional).
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

PATT = {k: Chem.MolFromSmarts(v) for k, v in {
    # aryl ketone, aryl aldehyde, or ring carbonyl of an aromatic-perceived pyranone/xanthone-type ring
    'aryl_carbonyl': '[$([CX3](=O)(a)[#6]),$([CX3H1](=O)a),$(c(=O)(~[#6])~[#6])]',
    'dicarbonyl': '[CX3](=O)[CX3](=O)',
    'carboxylic': 'C(=O)[OX2H1,OX1-]',
    'aza_n': '[nX2]',
    'triarylamine_N': '[NX3](a)(a)a',
    'arylamine_N': '[NX3;!$(N-C=O)](a)',
    'thioether_S': '[SX2](a)',
    'selenoether_Se': '[SeX2](a)',
    'phosphine_P': '[PX3](a)',
    'aryl_O_ether': '[OX2](a)',
}.items()}
HEAVY = {'S': 16, 'Se': 34, 'Br': 35, 'P': 15, 'Si': 14, 'Ge': 32, 'Cl': 17}


def largest_conjugated_aromatic_system(mol):
    """Atoms in the largest fused aromatic ring system (pi core)."""
    ri = mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    if not rings:
        return 0, 0
    # union-find over rings sharing >=2 atoms (fused)
    parent = list(range(len(rings)))

    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if len(rings[i] & rings[j]) >= 2:
                parent[f(i)] = f(j)
    sys = {}
    for i, r in enumerate(rings):
        sys.setdefault(f(i), [set(), 0])
        sys[f(i)][0] |= r
        sys[f(i)][1] += 1
    best = max(sys.values(), key=lambda v: len(v[0]))
    return len(best[0]), best[1]


def protio_smiles(smi):
    """Canonical SMILES with isotope labels removed (D -> H, implicit). Deuteration changes knr, not kp,
    so every descriptor is computed on the protio skeleton."""
    m = Chem.MolFromSmiles(smi)
    for a in m.GetAtoms():
        a.SetIsotope(0)
    return Chem.MolToSmiles(Chem.RemoveHs(m))


def physics_descriptors(smi):
    m = Chem.MolFromSmiles(protio_smiles(smi))
    f = {}
    sym = [a.GetSymbol() for a in m.GetAtoms()]
    for el in HEAVY:
        f[f'n_{el}'] = sym.count(el)
    z4 = sum(a.GetAtomicNum() ** 4 for a in m.GetAtoms() if a.GetAtomicNum() > 10)
    f['log_sumZ4_heavy'] = np.log10(1 + z4)
    f['max_Z'] = max(a.GetAtomicNum() for a in m.GetAtoms())
    # heavy atom bonded directly to an aromatic carbon (internal heavy-atom effect on the pi core)
    f['n_heavy_on_aromatic'] = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 10 and
                                   any(n.GetIsAromatic() and n.GetSymbol() == 'c' for n in a.GetNeighbors()))
    for k, p in PATT.items():
        f[f'n_{k}'] = len(m.GetSubstructMatches(p))
    f['n_npi_centres'] = f['n_aryl_carbonyl'] + f['n_aza_n'] + f['n_carboxylic']
    core_atoms, core_rings = largest_conjugated_aromatic_system(m)
    f['pi_core_atoms'] = core_atoms
    f['pi_core_rings'] = core_rings
    f['n_aromatic_rings'] = rdMolDescriptors.CalcNumAromaticRings(m)
    f['n_aromatic_atoms'] = sum(a.GetIsAromatic() for a in m.GetAtoms())
    f['heavy_atoms'] = m.GetNumHeavyAtoms()
    f['frac_aromatic'] = f['n_aromatic_atoms'] / f['heavy_atoms']
    f['n_rot_bonds'] = rdMolDescriptors.CalcNumRotatableBonds(m)
    f['frac_csp3'] = rdMolDescriptors.CalcFractionCSP3(m)
    f['tpsa'] = rdMolDescriptors.CalcTPSA(m)
    f['n_heteroatoms'] = sum(1 for s in sym if s not in ('C', 'H'))
    # donor-acceptor (CT) flag: amine/sulfide donor on a molecule with an n-pi* acceptor or extended core
    f['donor_count'] = f['n_arylamine_N'] + f['n_thioether_S'] + f['n_selenoether_Se']
    f['pi_core_fraction'] = core_atoms / f['heavy_atoms']
    # isotope labels are deliberately NOT a feature: deuteration changes knr, not kp
    return f


def featurize(smiles):
    return pd.DataFrame([physics_descriptors(s) for s in smiles])


CLASS_SMARTS = {k: Chem.MolFromSmarts(v) for k, v in {
    'ketone_aldehyde': '[$([CX3](=O)([#6])[#6]),$([CX3H1](=O)[#6]),$(c(=O)(~[#6])~[#6])]',
    'n_donor': '[$([NX3;!$(N-C=O);!$(N-S=O)](a)),$([nX3](a)(a)a),$([nH1])]',
    'aza_oxa_aromatic': '[nX2,o]',
    'acid_ester_imide': '[$([a]C(=O)[OX2,OX1-]),$([#6]C(=O)[NX3,n]C(=O)),$(c(=O)n)]',
}.items()}

# Molecular classes, in the order they are assigned (first match wins). The order follows the dominant
# kp mechanism: an n-pi* carbonyl sets kp first, then an internal heavy atom, then S, then B/Si/Ge/P centres,
# then donors (CT / mixed n,pi), then aza/oxa heteroaromatics, acids/esters, and finally pure hydrocarbons.
CLASSES = [
    'Ketones and aldehydes (n-pi*)',
    'Heavy-atom Br/I/Se compounds',
    'Sulfur compounds (thioethers, thiophenes, phenothiazines)',
    'Triarylboranes',
    'Si/Ge/P-centred aryls',
    'Arylamines and N-donor heterocycles (carbazole, phenoxazine, acridan)',
    'Aza- and oxa-heteroaromatics (phenazines, pyrazines, furans)',
    'Aromatic acids, esters and imides',
    'Polycyclic aromatic hydrocarbons',
]
CLASS_SHORT = {
    'Ketones and aldehydes (n-pi*)': 'Ketones/aldehydes',
    'Heavy-atom Br/I/Se compounds': 'Br/I/Se heavy atom',
    'Sulfur compounds (thioethers, thiophenes, phenothiazines)': 'Sulfur (S)',
    'Triarylboranes': 'Triarylboranes',
    'Si/Ge/P-centred aryls': 'Si/Ge/P-centred',
    'Arylamines and N-donor heterocycles (carbazole, phenoxazine, acridan)': 'Arylamines/N-donors',
    'Aza- and oxa-heteroaromatics (phenazines, pyrazines, furans)': 'Aza/oxa-heteroaromatics',
    'Aromatic acids, esters and imides': 'Acids/esters/imides',
    'Polycyclic aromatic hydrocarbons': 'PAHs',
    'other': 'other',
}


def molecular_class(smi):
    """Chemically motivated class of a molecule (computed on the protio skeleton, largest fragment)."""
    m = Chem.MolFromSmiles(protio_smiles(smi))
    frags = Chem.GetMolFrags(m, asMols=True)
    m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    syms = {a.GetSymbol() for a in m.GetAtoms()}
    if m.HasSubstructMatch(CLASS_SMARTS['ketone_aldehyde']):
        return CLASSES[0]
    if syms & {'Br', 'I', 'Se', 'Te'}:
        return CLASSES[1]
    if 'S' in syms:
        return CLASSES[2]
    if 'B' in syms:
        return CLASSES[3]
    if syms & {'Si', 'Ge', 'P'}:
        return CLASSES[4]
    if m.HasSubstructMatch(CLASS_SMARTS['n_donor']):
        return CLASSES[5]
    if m.HasSubstructMatch(CLASS_SMARTS['aza_oxa_aromatic']):
        return CLASSES[6]
    if m.HasSubstructMatch(CLASS_SMARTS['acid_ester_imide']):
        return CLASSES[7]
    if syms <= {'C'}:
        return CLASSES[8]
    return 'other'
