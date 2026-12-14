"""Publication figures (PNG 300 dpi + vector PDF), organised by molecular class.
Inputs: results/ from train_kp_models.py, evaluate_external.py, benchmark_models.py, mpnn_benchmark.py, data_variants.py.

Every visual setting (fonts, sizes, colours, markers, axis limits, labels, light/dark style, file formats, which
figures to draw) is read from a config dictionary. With no config the figures are identical to the manuscript.

Usage
  python make_figures.py                       # manuscript defaults
  python make_figures.py --config style.json   # any subset of the keys in DEFAULT_CONFIG
  python make_figures.py --print-defaults      # show every setting and its default
From Python / a notebook:
  import make_figures; make_figures.main({'font_family': 'Arial', 'formats': ['png', 'tiff'], 'dpi': 600})
"""
import argparse
import copy
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(D, '..', 'results')
RB = os.path.join(R, 'benchmark')
F = os.path.join(D, '..', 'figures')
sys.path.insert(0, D)
from features import CLASS_SHORT  # noqa: E402
import figure_metadata as FM  # noqa: E402
from model_selection import BASELINE, COMMON_FEATURES, DESCRIPTOR_MODELS, DISPLAY, SELECTED_MPNN  # noqa: E402

# Six largest classes get fixed categorical slots; the small classes fold into "Other classes"
MAIN_CLS = ['Arylamines/N-donors', 'Sulfur (S)', 'Br/I/Se heavy atom', 'PAHs', 'Aza/oxa-heteroaromatics', 'Ketones/aldehydes']
GROUPS = MAIN_CLS + ['Other classes']

# ---------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------
# Colour palettes: 7 class colours (in GROUPS order) and 3 series colours (used for CV / LOCO / 77 K bars and for
# model / TDDFT points). "manuscript" is the palette of the submitted figures.
PALETTES = {
    'manuscript': {'classes': ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2', '#9a9a9a'],
                   'series': ['#257de0', '#f47230', '#00b894']},
    'okabe-ito': {'classes': ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#999999'],
                  'series': ['#0072B2', '#E69F00', '#009E73']},
    'tableau': {'classes': ['#4e79a7', '#f28e2b', '#59a14f', '#e15759', '#b07aa1', '#76b7b2', '#bab0ac'],
                'series': ['#4e79a7', '#f28e2b', '#59a14f']},
    'viridis': {'classes': ['#440154', '#414487', '#2a788e', '#22a884', '#7ad151', '#fde725', '#9a9a9a'],
                'series': ['#414487', '#22a884', '#fde725']},
    'grayscale': {'classes': ['#111111', '#3a3a3a', '#5e5e5e', '#808080', '#a0a0a0', '#c0c0c0', '#d8d8d8'],
                  'series': ['#222222', '#777777', '#bbbbbb']},
}
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X']  # one per class group, so colour is never the only cue

# Text, axis, grid and background colours for the two styles
STYLES = {
    'light': {'ink': '#191919', 'ink2': '#666666', 'grid': '#e6e6e6', 'band': '#f0f0f0', 'bg': 'white'},
    'dark': {'ink': '#f2f2f2', 'ink2': '#b0b0b0', 'grid': '#3a3a3a', 'band': '#2b2b2b', 'bg': '#141414'},
}

# Journal column widths in cm (single column, double column)
JOURNALS = {
    'ACS': (8.25, 17.78), 'RSC': (8.3, 17.1), 'Elsevier': (9.0, 19.0), 'Wiley': (8.5, 17.5),
    'Nature': (8.9, 18.3), 'Science': (5.7, 18.3), 'APS/AIP': (8.6, 17.8),
}

# Figure name -> size in inches used in the manuscript (7.0 in = ACS double column, 17.78 cm)
ORIGINAL_SIZE = {
    'fig1_workflow': (7.09, 3.39), 'fig_class_structures': (7.0, 6.3), 'fig2_dataset': (7.0, 3.1),
    'fig3_model_comparison': (7.0, 3.3), 'fig4_parity': (7.0, 3.8), 'fig6_external_pooling': (7.0, 3.6),
    'fig_uncertainty_learning': (7.0, 2.6), 'figS3_class_bias': (7.0, 3.2), 'toc_graphic': (3.15, 1.57),
}
ALL_FIGURES = list(ORIGINAL_SIZE)
MANUSCRIPT_NAME = {
    'fig1_workflow': 'Figure1_workflow', 'fig_class_structures': 'Figure2_class_structures', 'fig2_dataset': 'Figure3_dataset',
    'fig3_model_comparison': 'Figure4_model_comparison', 'fig4_parity': 'Figure5_parity',
    'fig6_external_pooling': 'Figure6_external_pooling', 'fig_uncertainty_learning': 'Figure7_uncertainty_learning',
    'figS3_class_bias': 'FigureS1_class_bias', 'toc_graphic': 'TOC_graphic',
}

DEFAULT_CONFIG = {
    'figures': ALL_FIGURES,          # which figures to draw (names as in ORIGINAL_SIZE)
    'out_dir': None,                 # None = OrgPhosRate/figures
    'metadata_xlsx': True,           # also write OrgPhosRate_figure_metadata.xlsx (all plotted values and settings)
    'file_names': 'repo',            # 'repo' (fig2_dataset), 'manuscript' (Figure2_dataset) or 'both'
    'formats': ['png', 'pdf'],       # any of png, pdf, svg, tiff, eps
    'dpi': 300,                      # for png and tiff
    'font_family': 'DejaVu Sans',    # e.g. Arial, Helvetica, Liberation Sans, Times New Roman, DejaVu Serif
    'font_size': 10,                 # base size in pt; every other text size scales with it (manuscript: 10)
    'min_font_size': 7.5,            # smallest relative text size before scaling (on the 9 pt scale); raises tick-mark notes, legends and annotations
    'math_font': 'dejavusans',       # matplotlib mathtext: dejavusans, stix, stixsans, cm, custom (= font_family)
    'style': 'light',                # 'light' or 'dark'
    'palette': 'manuscript',         # a key of PALETTES
    'class_colors': {},              # override single classes, e.g. {'PAHs': '#000000'}
    'series_colors': {},             # override: cv, loco, ext77K, main, tddft, bar, curve, scatter
    'class_markers': {},             # override single classes, e.g. {'PAHs': 'h'}
    'use_class_markers': True,       # False = circles for every class (colour only)
    'marker_scale': 1.0,             # 1.0 = manuscript size; 1.5 = 50 % bigger markers
    'marker_edge': None,             # None = background colour (white in light style)
    'heatmap_cmap': 'Blues_r',       # Fig. 4a colour map (any matplotlib name)
    'heatmap_range': [0.45, 1.25],   # Fig. 4a colour scale limits (MAE)
    'bias_cmap': 'RdBu',             # Fig. S1 colour map
    'bias_range': [-1.2, 1.2],       # Fig. S1 colour scale limits
    'hist_range': [-2.75, 4.0],      # Fig. 3a x range (log10 kp)
    'hist_bin': 0.25,                # Fig. 3a bin width
    'parity_limits': None,           # Fig. 5 axes, None = automatic, or [lo, hi]
    'external_limits': [-2.4, 3.0],  # Fig. 6a axes [lo, hi]
    'parity_band': 0.5,              # half-width of the grey band around y = x (log units); 0 hides it
    'kp_symbol': 'log$_{10}$ $k_\\mathrm{p}$',  # kp quantity in axis labels (matplotlib mathtext: $..$ = maths)
    'kp_unit': '(s$^{-1}$)',                     # unit after the symbol, e.g. '/ s$^{-1}$'; '' to leave it out
    'panel_labels': 'a',             # 'a', '(a)', 'A', '(A)', 'a)', or 'none'
    'panel_label_bold': False,
    'show_titles': True,             # panel titles after the letter
    'show_stats': True,              # MAE / R2 / rho boxes on parity plots
    'show_legend': True,
    'grid': True,
    'sizes': {},                     # per figure: {'fig4_parity': {'width_cm': 17.1, 'height_cm': None}}
                                     #   or {'journal': 'RSC', 'columns': 2}; height None keeps the aspect ratio
}

CFG = copy.deepcopy(DEFAULT_CONFIG)
COL, MRK = {}, {}
INK = INK2 = GRID = BAND = BG = MEC = None
S1 = S2 = S3 = None
SER = {}
LOGKP = KPSYM = ''


_RC0 = {k: v for k, v in plt.rcParams.items() if k != 'backend'}  # rcParams before any figure settings were applied


def configure(cfg=None):
    """Merge cfg into the defaults and set the module-level style (colours, rcParams)."""
    global CFG, COL, MRK, INK, INK2, GRID, BAND, BG, MEC, S1, S2, S3, SER, LOGKP, KPSYM
    CFG = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in (cfg or {}).items():
        if k not in CFG:
            print(f'warning: unknown figure setting "{k}" ignored')
            continue
        CFG[k] = v
    st = STYLES[CFG['style']]
    INK, INK2, GRID, BAND, BG = st['ink'], st['ink2'], st['grid'], st['band'], st['bg']
    MEC = CFG['marker_edge'] or BG
    pal = PALETTES[CFG['palette']]
    COL = dict(zip(GROUPS, pal['classes']))
    COL.update(CFG['class_colors'])
    MRK = dict(zip(GROUPS, MARKERS)) if CFG['use_class_markers'] else {g: 'o' for g in GROUPS}
    MRK.update(CFG['class_markers'])
    S1, S2, S3 = pal['series']
    SER = {'cv': S1, 'loco': S2, 'ext77K': S3, 'main': S1, 'tddft': S3, 'bar': S1, 'curve': S1, 'scatter': S1}
    SER.update(CFG['series_colors'])
    KPSYM = CFG['kp_symbol']
    LOGKP = f"{KPSYM} {CFG['kp_unit']}".strip()
    plt.rcParams.update(_RC0)  # undo settings from an earlier call in the same session
    plt.rcParams.update({'text.hinting': 'no_hinting', 'font.family': CFG['font_family'], 'font.size': CFG['font_size'], 'axes.edgecolor': INK2,
                         'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': bool(CFG['grid']), 'grid.color': GRID, 'grid.linewidth': 0.6,
                         'legend.frameon': False, 'axes.axisbelow': True, 'savefig.dpi': CFG['dpi'], 'savefig.bbox': 'tight',
                         'mathtext.fontset': CFG['math_font'],
                         'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG})
    if CFG['style'] != 'light':
        plt.rcParams.update({'text.color': INK, 'legend.labelcolor': INK})
    if CFG['math_font'] == 'custom':
        plt.rcParams.update({'mathtext.rm': CFG['font_family'], 'mathtext.it': CFG['font_family'] + ':italic',
                             'mathtext.bf': CFG['font_family'] + ':bold', 'mathtext.sf': CFG['font_family'],
                             'mathtext.cal': CFG['font_family'], 'mathtext.tt': 'DejaVu Sans Mono'})
    return CFG


def fs(x):
    """Scale a font size written for a 9 pt base to the chosen base size, never below min_font_size."""
    return max(x, CFG['min_font_size']) * CFG['font_size'] / 9.0


def ms(area):
    """Scale a scatter marker area; marker_scale works on the marker diameter."""
    return area * CFG['marker_scale'] ** 2


def figsize(name):
    """Size in inches for a figure: the manuscript size unless CFG['sizes'][name] says otherwise."""
    w0, h0 = ORIGINAL_SIZE[name]
    s = CFG['sizes'].get(name) or {}
    w = s.get('width_cm')
    if w is None and s.get('columns'):
        single, double = JOURNALS[s.get('journal', 'ACS')]
        c = float(s['columns'])
        w = single if c <= 1 else double if c >= 2 else single + (double - single) * (c - 1)
    if w is None:
        return (w0, h0)
    w = w / 2.54
    h = s.get('height_cm')
    h = h / 2.54 if h else w * h0 / w0
    return (w, h)


def grp(cls_long):
    s = pd.Series(cls_long).map(CLASS_SHORT).fillna('other')
    return np.where(s.isin(MAIN_CLS), s, 'Other classes')


def wanted(name):
    return name in CFG['figures']


def out_dir():
    d = CFG['out_dir'] or F
    os.makedirs(d, exist_ok=True)
    return d


def save(fig, name):
    names = {'repo': [name], 'manuscript': [MANUSCRIPT_NAME[name]], 'both': [name, MANUSCRIPT_NAME[name]]}[CFG['file_names']]
    for n in names:
        for ext in CFG['formats']:
            ext = ext.lower().lstrip('.')
            p = os.path.join(out_dir(), f'{n}.{ext}')
            if ext in ('tif', 'tiff'):
                fig.savefig(p, dpi=CFG['dpi'], pil_kwargs={'compression': 'tiff_lzw'})
            else:
                fig.savefig(p)
    FM.record(fig, name)
    plt.close(fig)


def panel(letter):
    """Panel letter in the chosen style: 'a' -> a, '(a)' -> (a), 'A' -> A, 'a)' -> a), 'none' -> nothing."""
    st = CFG['panel_labels']
    if not letter or st == 'none':
        return ''
    L = letter.upper() if any(ch.isupper() for ch in st) else letter
    return st.replace('a', L).replace('A', L)


def title(ax, text, letter=None):
    """Panel title. Manuscript form: 'a  text' (letter, two spaces, text)."""
    lab = panel(letter)
    t = text if CFG['show_titles'] else ''
    if not lab and not t:
        return
    if CFG['panel_label_bold'] and lab:
        lab = f'$\\bf{{{lab}}}$'
    ax.set_title(f'{lab}  {t}' if lab and t else (lab or t), loc='left', fontsize=fs(9), color=INK)


def legend(ax_or_fig, **kw):
    if CFG['show_legend']:
        return ax_or_fig.legend(**kw)


def class_legend(fig, groups_present, y=-0.08, ncol=4):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=MRK[g], ls='', mfc=COL[g], mec=MEC, ms=7 * CFG['marker_scale'], label=g)
         for g in GROUPS if g in groups_present]
    legend(fig, handles=h, fontsize=fs(7.5), loc='lower center', ncol=ncol, bbox_to_anchor=(0.5, y))


def cell_text_color(cmap, norm, v, default_rule):
    """Annotation colour inside a heatmap cell. Manuscript colour maps keep the original rule."""
    if default_rule is not None:
        return default_rule
    r, g, b, _ = cmap(norm(v))
    return 'white' if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else '#191919'


def stats_text(ax, s):
    if CFG['show_stats']:
        ax.text(0.97, 0.04, s, transform=ax.transAxes, ha='right', va='bottom', fontsize=fs(7.5), color=INK)


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------
def fig_dataset(mol, rows):
    g = grp(mol.molecular_class)
    fig, ax = plt.subplots(1, 3, figsize=figsize('fig2_dataset'), gridspec_kw={'width_ratios': [0.85, 1.45, 1]})
    lo_h, hi_h = CFG['hist_range']
    bw = CFG['hist_bin']
    bins = np.arange(lo_h, hi_h + 0.01, bw)
    bottom = np.zeros(len(bins) - 1)
    for c in GROUPS:
        h, _ = np.histogram(mol.log10_kp[g == c], bins=bins)
        ax[0].bar(bins[:-1] + bw / 2, h, width=bw * 0.92, bottom=bottom, color=COL[c], edgecolor=BG, linewidth=0.3)
        bottom += h
    ax[0].set_xlabel(LOGKP); ax[0].set_ylabel('Structures')
    ax[0].xaxis.set_major_locator(plt.MultipleLocator(2))
    title(ax[0], f'Experimental $k_\\mathrm{{p}}$ (n = {len(mol)})', 'a')
    # composition by class and kp tier
    cnt = pd.crosstab(pd.Series(mol.molecular_class.map(CLASS_SHORT).values, name='c'), mol.kp_tier.values)
    cnt = cnt.reindex(columns=['measured', 'estimate']).fillna(0)
    cnt = cnt.loc[cnt.sum(axis=1).sort_values().index]
    yy = np.arange(len(cnt))
    ax[1].barh(yy, cnt.measured, color=SER['cv'], height=0.7, label='measured Φ$_{isc}$', edgecolor=BG, linewidth=1)
    ax[1].barh(yy, cnt.estimate, left=cnt.measured, color=SER['loco'], height=0.7, label='estimated Φ$_{isc}$',
               edgecolor=BG, linewidth=1)
    for i, (a, b) in enumerate(zip(cnt.measured, cnt.estimate)):
        ax[1].text(a + b + 0.3, i, f'{int(a + b)}', va='center', fontsize=fs(7), color=INK)
    ax[1].set_yticks(yy); ax[1].set_yticklabels(cnt.index, fontsize=fs(7)); ax[1].grid(axis='y', visible=False)
    ax[1].set_xlim(0, cnt.sum(axis=1).max() * 2.4)
    ax[1].set_xlabel('Structures'); legend(ax[1], fontsize=fs(7), loc='lower right', handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)
    title(ax[1], 'Structures per class', 'b')
    r = rows[rows.used_for_target].dropna(subset=['ET1_exp_eV'])
    rg = grp(r.molecular_class)
    for c in GROUPS:
        s = r[rg == c]
        FM.tag(ax[2].scatter(s.ET1_exp_eV, s.log10_kp, s=ms(24), c=COL[c], marker=MRK[c], edgecolors=MEC, linewidths=0.6), s['name'])
    rho = spearmanr(r.ET1_exp_eV, r.log10_kp).correlation
    ax[2].set_xlabel('$E_\\mathrm{T1}$ from phosphorescence peak (eV)'); ax[2].set_ylabel(LOGKP)
    title(ax[2], f'$k_\\mathrm{{p}}$ vs $E_\\mathrm{{T1}}$ (ρ = {rho:.2f})', 'c')
    class_legend(fig, set(g), y=0.0, ncol=4)
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.6)
    save(fig, 'fig2_dataset')
    return float(rho), int(len(r))


def fig_model_comparison(cmp_, mp):
    md_order = DESCRIPTOR_MODELS
    rows = [(t, f) for t in ('CV_MAE', 'LOCO_MAE', 'EXT77K_MAE') for f in ('Morgan fingerprint', 'Physics')]
    rlab = {'CV_MAE': 'CV', 'LOCO_MAE': 'LOCO', 'EXT77K_MAE': '77 K'}
    fig = plt.figure(figsize=figsize('fig3_model_comparison'))
    a0 = fig.add_axes([0.155, 0.27, 0.34, 0.63]); a1 = fig.add_axes([0.76, 0.27, 0.23, 0.63])
    M = np.array([[cmp_[(cmp_.features == f) & (cmp_.model == m)][t].mean() if len(cmp_[(cmp_.features == f) & (cmp_.model == m)]) else np.nan
                   for m in md_order] for t, f in rows])
    vmin, vmax = CFG['heatmap_range']
    cmap = plt.get_cmap(CFG['heatmap_cmap'])
    im = a0.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                a0.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=fs(7), color=cell_text_color(cmap, im.norm, v, None))
    a0.set_xticks(range(len(md_order))); a0.set_xticklabels(md_order, rotation=35, ha='right', fontsize=fs(7.5))
    a0.set_yticks(range(len(rows))); a0.set_yticklabels([f"{rlab[t]}, {'physics' if f == 'Physics' else 'Morgan'}" for t, f in rows], fontsize=fs(7.5))
    a0.grid(False)
    for k in (1, 3, 5):  # outline the physics rows used in panel b
        a0.add_patch(plt.Rectangle((-0.5, k - 0.5), len(md_order), 1, fill=False, ec=INK, lw=1.2, clip_on=False))
    cb = fig.colorbar(im, cax=fig.add_axes([0.505, 0.27, 0.012, 0.63])); cb.set_label('MAE', fontsize=fs(7.5)); cb.ax.tick_params(labelsize=fs(7))
    title(a0, 'Representation × model × test', 'a')
    # the eight compared models: descriptor models on the common feature set, D-MPNNs on the molecular graph
    best = cmp_[(cmp_.features == COMMON_FEATURES) & cmp_.model.isin(DESCRIPTOR_MODELS)]
    base = cmp_[cmp_.model == BASELINE].iloc[0]
    mp = mp[mp.model.isin(SELECTED_MPNN)] if len(mp) else mp
    tab = pd.concat([best, mp], ignore_index=True).sort_values('CV_MAE', ascending=False)
    labels = [DISPLAY.get(m, m).replace('Gradient boosting (LightGBM)', 'Gradient boosting\n(LightGBM)')
              for m in tab.model]
    yy = np.arange(len(tab)); h = 0.26
    for k, (col, c, lab) in enumerate([('CV_MAE', SER['cv'], 'grouped CV'), ('LOCO_MAE', SER['loco'], 'leave one class out'),
                                       ('EXT77K_MAE', SER['ext77K'], '77 K external')]):
        a1.barh(yy + (1 - k) * h, tab[col], height=h - 0.03, color=c, label=lab)
    a1.errorbar(tab.CV_MAE, yy + h, xerr=tab.CV_MAE_sd, fmt='none', ecolor=INK2, elinewidth=0.8, capsize=1.5)
    a1.axvline(base.CV_MAE, color=INK2, ls='--', lw=0.9, label='mean predictor (CV)')
    a1.set_yticks(yy); a1.set_yticklabels(labels, fontsize=fs(7)); a1.grid(axis='y', visible=False)
    a1.set_xlabel('MAE of ' + KPSYM)
    legend(a1, fontsize=fs(7), loc='upper center', bbox_to_anchor=(0.2, -0.2), ncol=2, columnspacing=1.0, handlelength=1.2)
    title(a1, 'The seven models compared', 'b')
    save(fig, 'fig3_model_comparison')


def parity(ax, y, p, g, t, letter, names=None):
    k = ~np.isnan(p)
    names = np.asarray(names if names is not None else [''] * len(y), dtype=object)
    y, p, g, names = y[k], p[k], g[k], names[k]
    if CFG['parity_limits']:
        lo, hi = CFG['parity_limits']
    else:
        lo, hi = min(y.min(), p.min()) - 0.3, max(y.max(), p.max()) + 0.3
    b = CFG['parity_band']
    if b:
        ax.fill_between([lo, hi], [lo - b, hi - b], [lo + b, hi + b], color=BAND, zorder=0, linewidth=0)
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls='--', zorder=1)
    for c in GROUPS:
        m = g == c
        FM.tag(ax.scatter(y[m], p[m], s=ms(26), c=COL[c], marker=MRK[c], edgecolors=MEC, linewidths=0.6, zorder=3), names[m])
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel('Experimental ' + KPSYM); ax.set_ylabel('Predicted ' + KPSYM)
    title(ax, t, letter)
    mae = np.mean(np.abs(p - y)); r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
    stats_text(ax, f'MAE {mae:.2f}\nR$^2$ {r2:.2f}\nρ {spearmanr(y, p).correlation:.2f}\nn = {len(y)}')


def fig_parity(oof):
    y, g = oof.log10_kp.values, grp(oof.molecular_class)
    fig, ax = plt.subplots(1, 2, figsize=figsize('fig4_parity'))
    parity(ax[0], y, oof.oof_main.values, g, 'Grouped CV', 'a', oof.name.values)
    parity(ax[1], y, oof.loco_main.values, g, 'Leave one class out', 'b', oof.name.values)
    class_legend(fig, set(g), y=0.0, ncol=4)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    save(fig, 'fig4_parity')


def _structure_png(smi, w=700, h=440):
    from io import BytesIO
    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    m = Chem.MolFromSmiles(smi)
    dr = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = dr.drawOptions()
    o.clearBackground = True
    o.setBackgroundColour((1, 1, 1, 0) if CFG['style'] == 'light' else (0.08, 0.08, 0.08, 1))
    if CFG['style'] == 'dark':
        o.setSymbolColour((0.95, 0.95, 0.95)); o.updateAtomPalette({6: (0.95, 0.95, 0.95)})
    o.bondLineWidth = 2
    o.fixedBondLength = 40
    o.padding = 0.05
    rdMolDraw2D.PrepareAndDrawMolecule(dr, m)
    dr.FinishDrawing()
    return np.asarray(Image.open(BytesIO(dr.GetDrawingText())))


def fig_class_structures(mol, max_heavy=34):
    """One representative training structure per molecular class: the member closest to the class median
    log10 kp (measured tier preferred, at most max_heavy heavy atoms so that it can be drawn legibly)."""
    from rdkit import Chem
    m = mol.copy()
    m['cls'] = m.molecular_class.map(CLASS_SHORT)
    m['nheavy'] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in m.smiles_protio]
    med = m.groupby('cls').log10_kp.median().sort_values()
    picks = []
    for c in med.index:
        g = m[(m.cls == c) & (m.nheavy <= max_heavy)]
        if not len(g):
            g = m[m.cls == c]
        prot = g[~g.deuterated.astype(bool)]
        g = prot if len(prot) else g
        meas = g[g.kp_tier == 'measured']
        g = meas if len(meas) else g
        r = g.iloc[(g.log10_kp - med[c]).abs().argsort().iloc[0]]
        picks.append((c, int((m.cls == c).sum()), med[c], r))
    nc = 3
    nr = int(np.ceil(len(picks) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=figsize('fig_class_structures'))
    for ax in axs.ravel():
        ax.axis('off')
    for k, (c, n, md, r) in enumerate(picks):
        ax = axs.ravel()[k]
        im = ax.imshow(_structure_png(r.smiles_protio), interpolation='lanczos')
        setattr(im, FM.LABELS, [f'{r["name"]} | {r.smiles_protio} | log10 kp = {r.log10_kp:.2f} | class median = {md:.2f}'])
        gc = c if c in MAIN_CLS else 'Other classes'
        ax.set_title(f'{c} (n = {n})', loc='left', fontsize=fs(7.5), color=COL[gc], fontweight='bold')
        nm = str(r['name']).split(' (')[0]
        nm = nm if len(nm) <= 32 else nm[:30] + '…'
        ax.text(0.0, -0.04, f'{nm}\n{KPSYM} = {r.log10_kp:.2f}  (class median {md:.2f})', transform=ax.transAxes,
                ha='left', va='top', fontsize=fs(7.5) * 0.9, color=INK2)
    fig.tight_layout(h_pad=2.2, w_pad=1.0)
    save(fig, 'fig_class_structures')


def fig_external_pooling(ext, var):
    fig, ax = plt.subplots(1, 2, figsize=figsize('fig6_external_pooling'), gridspec_kw={'width_ratios': [1, 1.3]})
    y = ext.log10_kp.values
    lo, hi = CFG['external_limits']
    b = CFG['parity_band']
    if b:
        ax[0].fill_between([lo, hi], [lo - b, hi - b], [lo + b, hi + b], color=BAND, zorder=0, linewidth=0)
    ax[0].plot([lo, hi], [lo, hi], color=INK2, lw=1, ls='--')
    mk = (lambda m: m) if CFG['use_class_markers'] else (lambda m: 'o')
    FM.tag(ax[0].scatter(y, ext.pred_main, s=ms(34), c=SER['main'], marker=mk('o'), edgecolors=MEC, linewidths=0.6, label='released model', zorder=3), ext.name)
    FM.tag(ax[0].scatter(y, ext.tddft_log10_kp, s=ms(34), c=SER['tddft'], marker=mk('^'), edgecolors=MEC, linewidths=0.6,
                  label='TDDFT (de Souza 2019)', zorder=3), ext.name)
    for _, r in ext.iterrows():
        if r.log10_kp > 1 or r.log10_kp < -1.8:
            off, ha = {'anthraquinone': ((-6, -11), 'right'), 'anthrone': ((6, -12), 'left')}.get(str(r['name']).lower(), ((4, -9), 'left'))
            if str(r['name']).lower() == 'anthraquinone':
                ax[0].annotate(r['name'], (r.log10_kp, r.pred_main), xytext=(min(2.45, hi - 0.3), -1.75), fontsize=fs(6.5), color=INK2,
                               ha='center', arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
                continue
            ax[0].annotate(r['name'], (r.log10_kp, r.pred_main), fontsize=fs(6.5), color=INK2, xytext=off, textcoords='offset points', ha=ha)
    ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi); ax[0].set_aspect('equal')
    base = KPSYM
    ax[0].set_xlabel(f'Experimental {base} (77 K)'); ax[0].set_ylabel(f'Predicted {base}')
    legend(ax[0], fontsize=fs(7), loc='upper center', bbox_to_anchor=(0.45, -0.25), ncol=1, handletextpad=0.2)
    title(ax[0], f'77 K benchmark (n = {len(ext)})', 'a')
    v = var[var.model == 'Extra trees'].reset_index(drop=True)
    yy = np.arange(len(v))[::-1]; h = 0.26
    for k, (col, c, lab) in enumerate([('CV_core_MAE', SER['cv'], 'grouped CV, measured RT-solid subset'),
                                       ('LOCO_solid_MAE', SER['loco'], 'leave one class out, RT-solid'),
                                       ('CV_ketones_MAE', SER['ext77K'], 'grouped CV, ketones/aldehydes')]):
        ax[1].barh(yy + (1 - k) * h, v[col], height=h - 0.03, color=c, label=lab)
    ax[1].set_yticks(yy); ax[1].set_yticklabels([f'{p}\n(n = {n})' for p, n in zip(v.pool, v.n_train)], fontsize=fs(7))
    ax[1].grid(axis='y', visible=False); ax[1].set_xlabel('MAE of ' + base)
    legend(ax[1], fontsize=fs(7), loc='upper center', bbox_to_anchor=(0.3, -0.25), ncol=1)
    title(ax[1], 'Training-pool variants (extra trees)', 'b')
    fig.tight_layout(w_pad=0.8)
    save(fig, 'fig6_external_pooling')


def fig_uncertainty_learning(uo, lc):
    fig, ax = plt.subplots(1, 3, figsize=figsize('fig_uncertainty_learning'), gridspec_kw={'width_ratios': [1, 1, 0.9]})
    y = uo.log10_kp.values
    for a, split, letter in zip(ax[:2], ('CV', 'LOCO'), 'ab'):
        p, s = uo[f'Gaussian process {split} pred'].values, uo[f'Gaussian process {split} sigma'].values
        k = ~np.isnan(p)
        FM.tag(a.scatter(s[k], np.abs(p[k] - y[k]), s=ms(22), c=SER['scatter'], edgecolors=MEC, linewidths=0.6), uo.name.values[k])
        xs = np.linspace(0, np.nanmax(s) * 1.05, 10)
        a.plot(xs, xs, color=INK2, lw=1, ls='--'); a.plot(xs, 2 * xs, color=INK2, lw=1, ls=':')
        cov1 = np.mean(np.abs(p[k] - y[k]) <= s[k]); cov2 = np.mean(np.abs(p[k] - y[k]) <= 2 * s[k])
        if CFG['show_stats']:
            a.text(0.03, 0.97, f'within 1σ: {cov1:.0%}\nwithin 2σ: {cov2:.0%}', transform=a.transAxes, ha='left', va='top', fontsize=fs(7.5))
        a.set_ylim(-0.1, np.nanmax(np.abs(p[k] - y[k])) * 1.3)
        a.set_xlabel('GP predictive σ (log units)'); a.set_ylabel('|error| (log units)')
        title(a, f"GP, {'grouped CV' if split == 'CV' else 'leave one class out'}", letter)
    a = ax[2]
    a.errorbar([x['n_train_mean'] for x in lc], [x['MAE_mean'] for x in lc], yerr=[x['MAE_sd'] for x in lc],
               color=SER['curve'], marker='o', ms=5 * CFG['marker_scale'], lw=2, capsize=2)
    a.set_xlabel('Training structures'); a.set_ylabel('Held-out MAE (log units)')
    title(a, 'Learning curve, extra trees', 'c')
    fig.tight_layout()
    save(fig, 'fig_uncertainty_learning')


def fig_class_errors(cbc, cmp_, mp_loco=None):
    keys = [(m, COMMON_FEATURES) for m in DESCRIPTOR_MODELS]
    t = cbc.set_index(['model', 'features'])
    rows = []
    for m, f in keys:
        s = t.loc[(m, f)].set_index('molecular_class')
        rows.append(s.bias.rename(DISPLAY.get(m, m)))
    B = pd.DataFrame(rows)
    B.columns = [CLASS_SHORT.get(c, c) for c in B.columns]
    n = t.loc[keys[0]].set_index('molecular_class').n
    keep = [CLASS_SHORT.get(c, c) for c in n.index if n[c] >= 3]
    B = B[keep]
    fig, ax = plt.subplots(figsize=figsize('figS3_class_bias'))
    vmin, vmax = CFG['bias_range']
    cmap = plt.get_cmap(CFG['bias_cmap'])
    im = ax.imshow(B.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    orig = CFG['bias_cmap'] == 'RdBu' and list(CFG['bias_range']) == [-1.2, 1.2]
    for i in range(B.shape[0]):
        for j in range(B.shape[1]):
            v = B.values[i, j]
            ax.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=fs(7),
                    color=cell_text_color(cmap, im.norm, v, ('white' if abs(v) > 0.75 else '#191919') if orig else None))
    ax.set_xticks(range(B.shape[1])); ax.set_xticklabels(B.columns, rotation=30, ha='right', fontsize=fs(7.5))
    ax.set_yticks(range(B.shape[0])); ax.set_yticklabels(B.index, fontsize=fs(7.5)); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label('mean signed error (pred − exp)', fontsize=fs(7.5))
    title(ax, 'Per-class bias under grouped CV (descriptor models, physics descriptors)')
    save(fig, 'figS3_class_bias')


def main(cfg=None):
    configure(cfg)
    FM.FIGS.clear()
    if wanted('fig2_dataset'):
        mol = pd.read_csv(os.path.join(D, '..', 'data', 'training_molecules.csv'))
        rows = pd.read_csv(os.path.join(D, '..', 'data', 'training_rows.csv'))
        rho, n_et = fig_dataset(mol, rows)
        json.dump({'kp_vs_ET1_spearman': rho, 'n_ET1_rows': n_et}, open(os.path.join(R, 'figure_numbers.json'), 'w'))
    if wanted('fig_class_structures'):
        fig_class_structures(pd.read_csv(os.path.join(D, '..', 'data', 'training_molecules.csv')))
    if wanted('fig3_model_comparison') or wanted('figS3_class_bias'):
        cmp_ = pd.read_csv(os.path.join(RB, 'model_comparison.csv'))
    if wanted('fig3_model_comparison'):
        mpf = sorted(f for f in glob.glob(os.path.join(RB, 'mpnn_comparison*.csv')) if not f.endswith('_all.csv'))
        mp = pd.concat([pd.read_csv(f) for f in mpf], ignore_index=True) if mpf else pd.DataFrame()
        mp = mp[mp.model.isin(SELECTED_MPNN)] if len(mp) else mp
        if len(mp) and 'features' not in mp:
            mp['features'] = 'graph'
        fig_model_comparison(cmp_, mp)
    if wanted('fig4_parity'):
        fig_parity(pd.read_csv(os.path.join(R, 'oof_predictions.csv')))
    if wanted('fig6_external_pooling'):
        fig_external_pooling(pd.read_csv(os.path.join(R, 'external_predictions.csv')), pd.read_csv(os.path.join(RB, 'data_variants.csv')))
    if wanted('fig_uncertainty_learning'):
        fig_uncertainty_learning(pd.read_csv(os.path.join(RB, 'uncertainty_oof.csv')), json.load(open(os.path.join(R, 'summary.json')))['learning_curve'])
    if wanted('figS3_class_bias'):
        fig_class_errors(pd.read_csv(os.path.join(RB, 'cv_by_class.csv')), cmp_)
    if wanted('fig1_workflow') or wanted('toc_graphic'):
        import make_schematic
        make_schematic.main(CFG)
    if CFG.get('metadata_xlsx'):
        x = FM.write_workbook(os.path.join(out_dir(), 'OrgPhosRate_figure_metadata.xlsx'), CFG, MANUSCRIPT_NAME)
        if x:
            print('figure metadata written to', os.path.abspath(x))
    print('figures written to', os.path.abspath(out_dir()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Draw the manuscript figures.')
    ap.add_argument('--config', help='JSON file with figure settings (any keys of DEFAULT_CONFIG)')
    ap.add_argument('--print-defaults', action='store_true', help='print every setting with its default and exit')
    a = ap.parse_args()
    if a.print_defaults:
        print(json.dumps(DEFAULT_CONFIG, indent=2, ensure_ascii=False))
        sys.exit()
    main(json.load(open(a.config)) if a.config else None)
