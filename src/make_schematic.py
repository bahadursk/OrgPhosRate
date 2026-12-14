"""Workflow schematic (Figure 1, drawn by workflow_figure.py) and table-of-contents graphic.

Uses the same settings as make_figures.py (font family and size, DPI, formats, output folder, file names, sizes,
light/dark style). With no settings the output is identical to the manuscript.
  python make_schematic.py [--config style.json]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))
F = os.path.join(D, '..', 'figures')
INK, INK2 = '#191919', '#555555'
FILL = ['#e3eefb', '#fde7db', '#d9f4ec', '#fdf0cf', '#fbe3ee']
EDGE = ['#257de0', '#f47230', '#00b894', '#c98a00', '#d9578d']
FONT_SCALE = 1.0

DESCRIBE = ['physics descriptors', 'RDKit, SOC proxies', 'Morgan fingerprints', 'graphs (D-MPNN)']
N_MODELS = 7
COMPARE4 = 'uncertainty'
PREDICT2 = 'RDKit descriptors only'


def _numbers():
    """Counts shown in the schematic, read from the data and results so that they stay current."""
    import json
    import pandas as pd
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    s = json.load(open(os.path.join(base, 'results', 'summary.json')))
    n_papers = len(pd.read_csv(os.path.join(base, 'data', 'sources.csv')))
    n_ext = json.load(open(os.path.join(base, 'results', 'external_summary.json')))['n']
    return dict(papers=n_papers, n=s['n_structures'], groups=s['n_groups'], classes=len(s['n_classes']),
                mae=s['main']['MAE_mean'], ext=n_ext)


def boxes_and_toc():
    k = _numbers()
    boxes = [
        ('1  Curate', [f"{k['papers']} papers, one table", 'Φp, τp, Φisc, DOI', 'kp = Φp/(Φisc·τp)', 'kp source flagged']),
        ('2  Organise', [f"{k['classes']} molecular classes", f"{k['n']} structures", f"{k['groups']} skeletons", 'median log kp']),
        ('3  Describe', DESCRIBE),
        ('4  Compare', [f'{N_MODELS} ML models', 'linear → GNN', 'grouped CV + LOCO', COMPARE4]),
        ('5  Test', [f"77 K test ({k['ext']})", 'vs TDDFT', 'applicability domain', 'released model']),
    ]
    toc = [('Curate', [f"{k['n']} RTP emitters", f"{k['classes']} molecular classes"]),
           ('Compare', [f'{N_MODELS} ML models', 'trees, kernels, GNNs']),
           ('Predict', [f"log kp, MAE {k['mae']:.2f}", PREDICT2])]
    return boxes, toc



def draw(ax, boxes, w=2.1, h=1.72, gap=0.16, title_size=9.5, body_size=6.9, step=0.3, top=0.56):
    for i, (t, lines) in enumerate(boxes):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                    fc=FILL[i], ec=EDGE[i], lw=1.2))
        ax.text(x + 0.1, h - 0.2, t, fontsize=title_size * FONT_SCALE, weight='bold', color=INK, va='center')
        for j, s in enumerate(lines):
            ax.text(x + 0.1, h - top - j * step, s, fontsize=body_size * FONT_SCALE, color=INK2, va='center')
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, h - 0.2), (x + w + gap - 0.02, h - 0.2),
                                         arrowstyle='-|>', mutation_scale=10, color=INK2, lw=1.2))
    ax.set_xlim(-0.05, len(boxes) * (w + gap) - gap + 0.05)
    ax.set_ylim(-0.05, h + 0.05)
    ax.axis('off')


def fig1_data():
    """Numbers, example emitters and grouped-CV predictions shown in Figure 1."""
    import pandas as pd
    from export_figure_data import EXAMPLES, group
    base = os.path.join(D, '..')
    k = _numbers()
    s = json.load(open(os.path.join(base, 'results', 'summary.json')))
    numbers = dict(papers=k['papers'], structures=k['n'], skeletons=k['groups'], classes=k['classes'], models=N_MODELS,
                   external_molecules=k['ext'], cv_mae=round(k['mae'], 2), n_desc=s['main']['n_features'])
    mol = pd.read_csv(os.path.join(base, 'data', 'training_molecules.csv'))
    ex = []
    for label, name in EXAMPLES:
        r = mol[mol.name == name].iloc[0]
        ex.append(dict(label=label, smiles=r.smiles_protio, log10_kp=r.log10_kp, class_group=group([r.molecular_class])[0]))
    o = pd.read_csv(os.path.join(base, 'results', 'oof_predictions.csv'))
    parity = pd.DataFrame({'name': o['name'], 'log10_kp': o.log10_kp, 'pred_grouped_cv': o.oof_main, 'class_group': group(o.molecular_class)})
    return numbers, pd.DataFrame(ex), parity


def draw_fig1(mf, cfg):
    import workflow_figure as W
    S = dict(W.DEFAULTS)
    sc = cfg['font_size'] / 10.0
    for key in ('heading_size', 'text_size', 'small_size', 'equation_size'):
        S[key] = S[key] * sc
    numbers, examples, parity = fig1_data()
    fig, ax = plt.subplots(figsize=mf.figsize('fig1_workflow'))
    fig.subplots_adjust(0, 0, 1, 1)
    W.draw_workflow(ax, S, numbers, examples, parity, mf.COL)
    mf.save(fig, 'fig1_workflow')


def main(cfg=None):
    """cfg: the settings dictionary of make_figures.py (only the keys that apply here are used)."""
    global FONT_SCALE
    import make_figures as mf
    cfg = mf.configure(cfg) if not (cfg is mf.CFG) else cfg  # full settings with defaults filled in
    FONT_SCALE = cfg['font_size'] * 12.0 / 130.0
    plt.rcParams.update({'font.size': 9 * FONT_SCALE, 'savefig.dpi': cfg['dpi'], 'savefig.bbox': 'tight',
                         'axes.grid': False})
    # (the boxes keep their pastel fills in the dark style; only the page background changes)
    if 'fig1_workflow' in cfg['figures']:
        draw_fig1(mf, cfg)
    jobs = []
    if 'toc_graphic' in cfg['figures']:  # TOC graphic: 8 cm x 4 cm
        jobs.append(('toc_graphic', boxes_and_toc()[1], dict(w=1.08, h=0.85, gap=0.1, title_size=7.5, body_size=4.8, step=0.2, top=0.42)))
    for name, boxes, kw in jobs:
        fig, ax = plt.subplots(figsize=mf.figsize(name))
        draw(ax, boxes, **kw)
        mf.save(fig, name)
    print('schematic written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Draw the workflow schematic and the TOC graphic.')
    ap.add_argument('--config', help='JSON file with figure settings (see make_figures.py --print-defaults)')
    a = ap.parse_args()
    main(json.load(open(a.config)) if a.config else None)
