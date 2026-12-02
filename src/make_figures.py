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
from model_selection import BASELINE, COMMON_FEATURES, DESCRIPTOR_MODELS, DISPLAY, SELECTED_MPNN  # noqa: E402

# Six largest classes get fixed categorical slots; the small classes fold into "Other classes"
MAIN_CLS = ['Arylamines/N-donors', 'Sulfur (S)', 'Br/I/Se heavy atom', 'PAHs', 'Aza/oxa-heteroaromatics', 'Ketones/aldehydes']
GROUPS = MAIN_CLS + ['Other classes']

# ---------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------
# Colour palettes: 7 class colours (in GROUPS order) and 3 series colours (used for CV / LOCO / 77 K bars and for
# main / fast / TDDFT points). "manuscript" is the palette of the submitted figures.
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

# Figure name -> size in inches used in the manuscript
ORIGINAL_SIZE = {
    'fig1_workflow': (7.2, 1.75), 'fig2_dataset': (11, 3.3), 'fig3_model_comparison': (11, 4.3),
    'fig4_parity': (10.5, 3.7), 'fig5_importance': (5.2, 4.0), 'fig6_external_pooling': (10, 3.9),
    'figS1_uncertainty': (8.6, 3.4), 'figS2_learning_curve': (4.2, 3.0), 'figS3_class_bias': (7.4, 3.3),
    'toc_graphic': (3.15, 1.57),
}
ALL_FIGURES = list(ORIGINAL_SIZE)
MANUSCRIPT_NAME = {
    'fig1_workflow': 'Figure1_workflow', 'fig2_dataset': 'Figure2_dataset', 'fig3_model_comparison': 'Figure3_model_comparison',
    'fig4_parity': 'Figure4_parity', 'fig5_importance': 'Figure5_importance', 'fig6_external_pooling': 'Figure6_external_pooling',
    'figS1_uncertainty': 'FigureS1_uncertainty', 'figS2_learning_curve': 'FigureS2_learning_curve',
    'figS3_class_bias': 'FigureS3_class_bias', 'toc_graphic': 'TOC_graphic',
}

DEFAULT_CONFIG = {
    'figures': ALL_FIGURES,          # which figures to draw (names as in ORIGINAL_SIZE)
    'out_dir': None,                 # None = OrgPhosRate/figures
    'file_names': 'repo',            # 'repo' (fig2_dataset), 'manuscript' (Figure2_dataset) or 'both'
    'formats': ['png', 'pdf'],       # any of png, pdf, svg, tiff, eps
    'dpi': 300,                      # for png and tiff
    'font_family': 'DejaVu Sans',    # e.g. Arial, Helvetica, Liberation Sans, Times New Roman, DejaVu Serif
    'font_size': 9,                  # base size in pt; every other text size scales with it (manuscript: 9)
    'math_font': 'dejavusans',       # matplotlib mathtext: dejavusans, stix, stixsans, cm, custom (= font_family)
    'style': 'light',                # 'light' or 'dark'
    'palette': 'manuscript',         # a key of PALETTES
    'class_colors': {},              # override single classes, e.g. {'PAHs': '#000000'}
    'series_colors': {},             # override: cv, loco, ext77K, main, fast, tddft, bar, curve, scatter
    'class_markers': {},             # override single classes, e.g. {'PAHs': 'h'}
    'use_class_markers': True,       # False = circles for every class (colour only)
    'marker_scale': 1.0,             # 1.0 = manuscript size; 1.5 = 50 % bigger markers
    'marker_edge': None,             # None = background colour (white in light style)
    'heatmap_cmap': 'Blues_r',       # Fig. 3a colour map (any matplotlib name)
    'heatmap_range': [0.48, 0.78],   # Fig. 3a colour scale limits (CV MAE)
    'bias_cmap': 'RdBu',             # Fig. S3 colour map
    'bias_range': [-1.2, 1.2],       # Fig. S3 colour scale limits
    'hist_range': [-2.75, 4.0],      # Fig. 2a x range (log10 kp)
    'hist_bin': 0.25,                # Fig. 2a bin width
    'parity_limits': None,           # Fig. 4 axes, None = automatic, or [lo, hi]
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
    SER = {'cv': S1, 'loco': S2, 'ext77K': S3, 'main': S1, 'fast': S2, 'tddft': S3, 'bar': S1, 'curve': S1, 'scatter': S1}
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
    """Scale a manuscript font size (written for a 9 pt base) to the chosen base size."""
    return x * CFG['font_size'] / 9.0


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
    fig, ax = plt.subplots(1, 3, figsize=figsize('fig2_dataset'), gridspec_kw={'width_ratios': [1.1, 1, 1]})
    lo_h, hi_h = CFG['hist_range']
    bw = CFG['hist_bin']
    bins = np.arange(lo_h, hi_h + 0.01, bw)
    bottom = np.zeros(len(bins) - 1)
    for c in GROUPS:
        h, _ = np.histogram(mol.log10_kp[g == c], bins=bins)
        ax[0].bar(bins[:-1] + bw / 2, h, width=bw * 0.92, bottom=bottom, color=COL[c], edgecolor=BG, linewidth=1)
        bottom += h
    ax[0].set_xlabel(LOGKP); ax[0].set_ylabel('Structures')
    title(ax[0], f'Experimental $k_\\mathrm{{p}}$ ({len(mol)} structures)', 'a')
    # composition by class and kp tier
    cnt = pd.crosstab(pd.Series(mol.molecular_class.map(CLASS_SHORT).values, name='c'), mol.kp_tier.values)
    cnt = cnt.reindex(columns=['measured', 'estimate']).fillna(0)
    cnt = cnt.loc[cnt.sum(axis=1).sort_values().index]
    yy = np.arange(len(cnt))
    ax[1].barh(yy, cnt.measured, color=SER['cv'], height=0.7, label='measured (reported/derived)', edgecolor=BG, linewidth=1)
    ax[1].barh(yy, cnt.estimate, left=cnt.measured, color=SER['loco'], height=0.7, label='estimate (Φ$_{isc}$ = 1 − Φ$_f$)',
               edgecolor=BG, linewidth=1)
    for i, (a, b) in enumerate(zip(cnt.measured, cnt.estimate)):
        ax[1].text(a + b + 0.3, i, f'{int(a + b)}', va='center', fontsize=fs(7), color=INK)
    ax[1].set_yticks(yy); ax[1].set_yticklabels(cnt.index, fontsize=fs(7.5)); ax[1].grid(axis='y', visible=False)
    ax[1].set_xlabel('Structures'); legend(ax[1], fontsize=fs(7), loc='lower right')
    title(ax[1], 'Composition by molecular class', 'b')
    r = rows[rows.used_for_target].dropna(subset=['ET1_exp_eV'])
    rg = grp(r.molecular_class)
    for c in GROUPS:
        s = r[rg == c]
        ax[2].scatter(s.ET1_exp_eV, s.log10_kp, s=ms(24), c=COL[c], marker=MRK[c], edgecolors=MEC, linewidths=0.6)
    rho = spearmanr(r.ET1_exp_eV, r.log10_kp).correlation
    ax[2].set_xlabel('$E_\\mathrm{T1}$ from phosphorescence peak (eV)'); ax[2].set_ylabel(LOGKP)
    title(ax[2], f'$k_\\mathrm{{p}}$ vs triplet energy (n = {len(r)}, ρ = {rho:.2f})', 'c')
    class_legend(fig, set(g), y=-0.12, ncol=7)
    fig.tight_layout()
    save(fig, 'fig2_dataset')
    return float(rho), int(len(r))


def fig_model_comparison(cmp_, mp):
    fs_order = ['Morgan fingerprint', 'Physics', 'Physics + kISC', 'Physics + kISC + kr', 'Physics + kISC + tau_p',
                'Physics + kISC + T1(exp)', 'Physics + xTB', 'Physics + kISC + xTB', 'Physics + all transfer + xTB']
    md_order = DESCRIPTOR_MODELS
    fig = plt.figure(figsize=figsize('fig3_model_comparison'))
    a0 = fig.add_axes([0.06, 0.12, 0.36, 0.78]); a1 = fig.add_axes([0.58, 0.12, 0.41, 0.78])
    M = cmp_.pivot(index='features', columns='model', values='CV_MAE').reindex(index=fs_order, columns=md_order)
    vmin, vmax = CFG['heatmap_range']
    cmap = plt.get_cmap(CFG['heatmap_cmap'])
    im = a0.imshow(M.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    orig = CFG['heatmap_cmap'] == 'Blues_r' and list(CFG['heatmap_range']) == [0.48, 0.78]
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if np.isfinite(v):
                a0.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=fs(7),
                        color=cell_text_color(cmap, im.norm, v, ('white' if v < 0.56 else '#191919') if orig else None))
    a0.set_xticks(range(len(md_order))); a0.set_xticklabels(md_order, rotation=35, ha='right', fontsize=fs(7.5))
    a0.set_yticks(range(len(fs_order))); a0.set_yticklabels(fs_order, fontsize=fs(7.5)); a0.grid(False)
    r0 = fs_order.index(COMMON_FEATURES)  # outline the common feature set used in panel b
    a0.add_patch(plt.Rectangle((-0.5, r0 - 0.5), len(md_order), 1, fill=False, ec=INK, lw=1.4, clip_on=False))
    cb = fig.colorbar(im, ax=a0, fraction=0.04, pad=0.02); cb.set_label('CV MAE', fontsize=fs(7.5)); cb.ax.tick_params(labelsize=fs(7))
    title(a0, 'Grouped-CV MAE, feature set × model', 'a')
    # the eight compared models: descriptor models on the common feature set, D-MPNNs on the molecular graph
    best = cmp_[(cmp_.features == COMMON_FEATURES) & cmp_.model.isin(DESCRIPTOR_MODELS)]
    base = cmp_[cmp_.model == BASELINE].iloc[0]
    mp = mp[mp.model.isin(SELECTED_MPNN)] if len(mp) else mp
    tab = pd.concat([best, mp], ignore_index=True).sort_values('CV_MAE', ascending=False)
    labels = [DISPLAY.get(m, m).replace('Gradient boosting (LightGBM)', 'Gradient boosting\n(LightGBM)')
              .replace('D-MPNN, pretrained (transfer)', 'D-MPNN, pretrained\n(transfer)') for m in tab.model]
    yy = np.arange(len(tab)); h = 0.26
    for k, (col, c, lab) in enumerate([('CV_MAE', SER['cv'], 'grouped CV'), ('LOCO_MAE', SER['loco'], 'leave one class out'),
                                       ('EXT77K_MAE', SER['ext77K'], '77 K external')]):
        a1.barh(yy + (1 - k) * h, tab[col], height=h - 0.03, color=c, label=lab)
    a1.errorbar(tab.CV_MAE, yy + h, xerr=tab.CV_MAE_sd, fmt='none', ecolor=INK2, elinewidth=0.8, capsize=1.5)
    a1.axvline(base.CV_MAE, color=INK2, ls='--', lw=0.9)
    a1.text(base.CV_MAE, len(tab) - 0.4, ' mean predictor (CV)', fontsize=fs(6.5), color=INK2, va='bottom')
    a1.set_yticks(yy); a1.set_yticklabels(labels, fontsize=fs(6.3)); a1.grid(axis='y', visible=False)
    a1.set_xlabel('MAE of ' + KPSYM)
    legend(a1, fontsize=fs(7), loc='upper center', bbox_to_anchor=(0.4, -0.11), ncol=3)
    title(a1, 'The eight models compared', 'b')
    save(fig, 'fig3_model_comparison')


def parity(ax, y, p, g, t, letter):
    k = ~np.isnan(p)
    y, p, g = y[k], p[k], g[k]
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
        ax.scatter(y[m], p[m], s=ms(26), c=COL[c], marker=MRK[c], edgecolors=MEC, linewidths=0.6, zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel('Experimental ' + KPSYM); ax.set_ylabel('Predicted ' + KPSYM)
    title(ax, t, letter)
    mae = np.mean(np.abs(p - y)); r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
    stats_text(ax, f'MAE {mae:.2f}\nR$^2$ {r2:.2f}\nρ {spearmanr(y, p).correlation:.2f}\nn = {len(y)}')


def fig_parity(oof):
    y, g = oof.log10_kp.values, grp(oof.molecular_class)
    fig, ax = plt.subplots(1, 3, figsize=figsize('fig4_parity'))
    parity(ax[0], y, oof.oof_main.values, g, 'Main model, grouped CV', 'a')
    parity(ax[1], y, oof.loco_main.values, g, 'Main model, leave one class out', 'b')
    parity(ax[2], y, oof.oof_fast.values, g, 'Fast model (no xTB), grouped CV', 'c')
    class_legend(fig, set(g), y=-0.06, ncol=7)
    fig.tight_layout()
    save(fig, 'fig4_parity')


NICE = {'pred_log10_kISC_TADF': 'TADF-learned log kISC', 'pred_log10_kr_fluor': 'fluorescence-learned log kr',
        'pred_log10_tau_p_RTP': 'RTP-learned log τp', 'xtb_ET1_adia_eV': 'xTB adiabatic E(T1)',
        'xtb_ET1_vert_eV': 'xTB vertical E(T1)', 'xtb_T1_reorg_eV': 'xTB T1 relaxation', 'xtb_gap_eV': 'xTB HOMO–LUMO gap',
        'xtb_dq_heavy': 'xTB T1 charge shift on heavy atoms/C=O', 'n_aryl_carbonyl': 'aryl carbonyl count', 'pi_core_fraction': 'π-core fraction',
        'max_Z': 'heaviest atomic number', 'n_heteroatoms': 'heteroatom count', 'n_Se': 'Se count', 'heavy_atoms': 'heavy-atom count',
        'n_aromatic_atoms': 'aromatic-atom count', 'n_selenoether_Se': 'aryl selenoether count', 'frac_aromatic': 'aromatic fraction',
        'frac_csp3': 'sp3-carbon fraction', 'log_sumZ4_heavy': 'log ΣZ⁴', 'n_rot_bonds': 'rotatable bonds', 'n_npi_centres': 'n–π* centres',
        'pi_core_rings': 'π-core rings', 'n_arylamine_N': 'arylamine N count', 'tpsa': 'TPSA', 'n_triarylamine_N': 'triarylamine N count',
        'pi_core_atoms': 'π-core atoms', 'n_aromatic_rings': 'aromatic rings', 'donor_count': 'donor count', 'n_aza_n': 'aza N count',
        'n_S': 'S count', 'n_thioether_S': 'aryl thioether count', 'n_dicarbonyl': '1,2-dicarbonyl count', 'n_Br': 'Br count',
        'n_heavy_on_aromatic': 'heavy atoms on aromatic C', 'n_carboxylic': 'carboxylic acid count', 'n_aryl_O_ether': 'aryl ether O count',
        'n_Si': 'Si count', 'n_P': 'P count', 'n_Ge': 'Ge count', 'n_Cl': 'Cl count', 'n_phosphine_P': 'aryl phosphine count'}


def fig_importance(imp, n_top=14):
    top = imp.head(n_top).iloc[::-1]
    fig, ax = plt.subplots(figsize=figsize('fig5_importance'))
    yy = np.arange(len(top))
    ax.barh(yy, top.importance_MAE, xerr=top.sd_over_folds, color=SER['bar'], height=0.65,
            error_kw=dict(ecolor=INK2, elinewidth=0.8, capsize=1.5))
    ax.set_yticks(yy); ax.set_yticklabels([NICE.get(k, k) for k in top.index], fontsize=fs(7.5)); ax.grid(axis='y', visible=False)
    ax.set_xlabel('Increase in held-out MAE when shuffled (log units)')
    title(ax, 'Permutation importance, main model')
    save(fig, 'fig5_importance')


def fig_external_pooling(ext, var):
    fig, ax = plt.subplots(1, 2, figsize=figsize('fig6_external_pooling'), gridspec_kw={'width_ratios': [1, 1.25]})
    y = ext.log10_kp.values
    lo, hi = CFG['external_limits']
    b = CFG['parity_band']
    if b:
        ax[0].fill_between([lo, hi], [lo - b, hi - b], [lo + b, hi + b], color=BAND, zorder=0, linewidth=0)
    ax[0].plot([lo, hi], [lo, hi], color=INK2, lw=1, ls='--')
    mk = (lambda m: m) if CFG['use_class_markers'] else (lambda m: 'o')
    ax[0].scatter(y, ext.pred_main, s=ms(34), c=SER['main'], marker=mk('o'), edgecolors=MEC, linewidths=0.6, label='main model', zorder=3)
    ax[0].scatter(y, ext.pred_fast, s=ms(30), c=SER['fast'], marker=mk('s'), edgecolors=MEC, linewidths=0.6, label='fast model', zorder=3)
    ax[0].scatter(y, ext.tddft_log10_kp, s=ms(34), c=SER['tddft'], marker=mk('^'), edgecolors=MEC, linewidths=0.6,
                  label='TDDFT (de Souza 2019)', zorder=3)
    for _, r in ext.iterrows():
        if r.log10_kp > 1 or r.log10_kp < -1.8:
            off, ha = {'anthraquinone': ((-6, -11), 'right'), 'anthrone': ((6, -12), 'left')}.get(str(r['name']).lower(), ((4, -9), 'left'))
            if str(r['name']).lower() == 'anthraquinone':
                ax[0].annotate(r['name'], (r.log10_kp, r.pred_main), xytext=(min(2.45, hi - 0.3), -1.3), fontsize=fs(6.5), color=INK2,
                               ha='center', arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
                continue
            ax[0].annotate(r['name'], (r.log10_kp, r.pred_main), fontsize=fs(6.5), color=INK2, xytext=off, textcoords='offset points', ha=ha)
    ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi); ax[0].set_aspect('equal')
    base = KPSYM
    ax[0].set_xlabel(f'Experimental {base} (77 K)'); ax[0].set_ylabel(f'Predicted {base}')
    legend(ax[0], fontsize=fs(7), loc='upper left')
    title(ax[0], f'77 K benchmark, never used in training (n = {len(ext)})', 'a')
    v = var[var.model == 'Extra trees'].reset_index(drop=True)
    yy = np.arange(len(v))[::-1]; h = 0.26
    for k, (col, c, lab) in enumerate([('CV_core_MAE', SER['cv'], 'grouped CV, measured RT-solid subset'),
                                       ('LOCO_solid_MAE', SER['loco'], 'leave one class out, RT-solid'),
                                       ('CV_ketones_MAE', SER['ext77K'], 'grouped CV, ketones/aldehydes')]):
        ax[1].barh(yy + (1 - k) * h, v[col], height=h - 0.03, color=c, label=lab)
    ax[1].set_yticks(yy); ax[1].set_yticklabels([f'{p}\n(n = {n})' for p, n in zip(v.pool, v.n_train)], fontsize=fs(7))
    ax[1].grid(axis='y', visible=False); ax[1].set_xlabel('MAE of ' + base)
    legend(ax[1], fontsize=fs(7), loc='lower right', bbox_to_anchor=(1.0, -0.42))
    title(ax[1], 'Training-pool variants (extra trees, main features)', 'b')
    fig.tight_layout()
    save(fig, 'fig6_external_pooling')


def fig_uncertainty(uo):
    fig, ax = plt.subplots(1, 2, figsize=figsize('figS1_uncertainty'))
    y = uo.log10_kp.values
    for a, split in zip(ax, ('CV', 'LOCO')):
        p, s = uo[f'Gaussian process {split} pred'].values, uo[f'Gaussian process {split} sigma'].values
        k = ~np.isnan(p)
        a.scatter(s[k], np.abs(p[k] - y[k]), s=ms(22), c=SER['scatter'], edgecolors=MEC, linewidths=0.6)
        xs = np.linspace(0, np.nanmax(s) * 1.05, 10)
        a.plot(xs, xs, color=INK2, lw=1, ls='--'); a.plot(xs, 2 * xs, color=INK2, lw=1, ls=':')
        cov1 = np.mean(np.abs(p[k] - y[k]) <= s[k]); cov2 = np.mean(np.abs(p[k] - y[k]) <= 2 * s[k])
        if CFG['show_stats']:
            a.text(0.97, 0.95, f'within 1σ: {cov1:.0%}\nwithin 2σ: {cov2:.0%}', transform=a.transAxes, ha='right', va='top', fontsize=fs(7.5))
        a.set_xlabel('GP predictive σ (log units)'); a.set_ylabel('|error| (log units)')
        title(a, f"Gaussian process, {'grouped CV' if split == 'CV' else 'leave one class out'}", 'a' if split == 'CV' else 'b')
    fig.tight_layout()
    save(fig, 'figS1_uncertainty')


def fig_learning(lc):
    fig, ax = plt.subplots(figsize=figsize('figS2_learning_curve'))
    ax.errorbar([x['n_train_mean'] for x in lc], [x['MAE_mean'] for x in lc], yerr=[x['MAE_sd'] for x in lc],
                color=SER['curve'], marker='o', ms=5 * CFG['marker_scale'], lw=2, capsize=2)
    ax.set_xlabel('Training structures'); ax.set_ylabel('Held-out MAE (log units)')
    title(ax, 'Learning curve, main model')
    save(fig, 'figS2_learning_curve')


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
    title(ax, 'Per-class bias under grouped CV (descriptor models, common feature set)')
    save(fig, 'figS3_class_bias')


def main(cfg=None):
    configure(cfg)
    if wanted('fig2_dataset'):
        mol = pd.read_csv(os.path.join(D, '..', 'data', 'training_molecules.csv'))
        rows = pd.read_csv(os.path.join(D, '..', 'data', 'training_rows.csv'))
        rho, n_et = fig_dataset(mol, rows)
        json.dump({'kp_vs_ET1_spearman': rho, 'n_ET1_rows': n_et}, open(os.path.join(R, 'figure_numbers.json'), 'w'))
    if wanted('fig3_model_comparison') or wanted('figS3_class_bias'):
        cmp_ = pd.read_csv(os.path.join(RB, 'model_comparison.csv'))
    if wanted('fig3_model_comparison'):
        mpf = sorted(f for f in glob.glob(os.path.join(RB, 'mpnn_comparison_*.csv')) if not f.endswith('_all.csv'))
        mp = pd.concat([pd.read_csv(f) for f in mpf], ignore_index=True) if mpf else pd.DataFrame()
        mp = mp[mp.model.isin(SELECTED_MPNN)] if len(mp) else mp
        if len(mp) and 'features' not in mp:
            mp['features'] = 'graph'
        fig_model_comparison(cmp_, mp)
    if wanted('fig4_parity'):
        fig_parity(pd.read_csv(os.path.join(R, 'oof_predictions.csv')))
    if wanted('fig5_importance'):
        fig_importance(pd.read_csv(os.path.join(R, 'permutation_importance.csv'), index_col=0))
    if wanted('fig6_external_pooling'):
        fig_external_pooling(pd.read_csv(os.path.join(R, 'external_predictions.csv')), pd.read_csv(os.path.join(RB, 'data_variants.csv')))
    if wanted('figS1_uncertainty'):
        fig_uncertainty(pd.read_csv(os.path.join(RB, 'uncertainty_oof.csv')))
    if wanted('figS2_learning_curve'):
        fig_learning(json.load(open(os.path.join(R, 'summary.json')))['learning_curve'])
    if wanted('figS3_class_bias'):
        fig_class_errors(pd.read_csv(os.path.join(RB, 'cv_by_class.csv')), cmp_)
    if wanted('fig1_workflow') or wanted('toc_graphic'):
        import make_schematic
        make_schematic.main(CFG)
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
