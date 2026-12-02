"""Workflow schematic (manuscript Fig. 1) and table-of-contents graphic.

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

BOXES = [
    ('1  Curate', ['50 papers, one table', 'Φp, τp, Φisc, host, DOI', 'kp = Φp/(Φisc·τp)', 'kp source flagged']),
    ('2  Organise', ['9 molecular classes', '76 RT solid structures', '68 skeletons', 'median log kp']),
    ('3  Describe', ['physics descriptors', 'kISC, kr, τp transfer', 'GFN2-xTB triplet', 'graphs (MPNN)']),
    ('4  Compare', ['8 ML models', 'linear → GNN', 'grouped CV + LOCO', 'σ, interpretability']),
    ('5  Test', ['77 K benchmark (12)', 'vs TDDFT', 'applicability domain', 'released model']),
]
TOC = [('Curate', ['76 RTP emitters', '9 molecular classes']), ('Compare', ['8 ML models', 'trees, kernels, GNNs']),
       ('Predict', ['log kp, MAE 0.50', 'xTB + transfer'])]


def draw(ax, boxes, w=1.95, h=1.55, gap=0.22, title_size=8.5, body_size=6.4, step=0.27, top=0.5):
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


def main(cfg=None):
    """cfg: the settings dictionary of make_figures.py (only the keys that apply here are used)."""
    global FONT_SCALE
    import make_figures as mf
    cfg = mf.configure(cfg) if not (cfg is mf.CFG) else cfg  # full settings with defaults filled in
    FONT_SCALE = cfg['font_size'] / 9.0
    plt.rcParams.update({'font.size': 8 * FONT_SCALE, 'savefig.dpi': cfg['dpi'], 'savefig.bbox': 'tight',
                         'axes.grid': False})
    # (the boxes keep their pastel fills in the dark style; only the page background changes)
    jobs = []
    if 'fig1_workflow' in cfg['figures']:
        jobs.append(('fig1_workflow', BOXES, {}))
    if 'toc_graphic' in cfg['figures']:  # Digital Discovery TOC: 8 cm x 4 cm
        jobs.append(('toc_graphic', TOC, dict(w=1.08, h=0.85, gap=0.1, title_size=7, body_size=4.8, step=0.2, top=0.42)))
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
