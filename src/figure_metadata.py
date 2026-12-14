"""Collect the metadata of every drawn figure and write it to one Excel workbook.

make_figures.py calls record(fig, name) just before each figure is saved, and write_workbook(path, cfg) at the end.
Nothing here changes how a figure looks: the plotted values are read back from the matplotlib objects, so the
workbook holds exactly what is drawn (after any axis-range or style settings).

Sheets
  README        what each sheet and column means
  Figures       one row per figure: file name, manuscript name, size, dpi, fonts, number of panels, source files
  Panels        one row per panel (axes): title, axis labels, ranges, scales, ticks, position in the figure
  Settings      every figure setting used for this run (the config of make_figures.py)
  Data_<fig>    one sheet per figure with every plotted value: points, lines, bars, heatmap cells, error bars,
                shaded bands and text annotations, with colour, marker and the molecule name where there is one
"""
import os
import re

import numpy as np
import pandas as pd
from matplotlib.colors import to_hex

FIGS = {}      # figure name -> dict(info=..., panels=[...], data=[...])
LABELS = '_orgphosrate_labels'
SOURCES = {
    'fig1_workflow': 'schematic (counts from data/sources.csv and results/summary.json; example structures from data/training_molecules.csv; inset from results/oof_predictions.csv)',
    'fig_class_structures': 'data/training_molecules.csv (structure drawn with RDKit from smiles_protio)',
    'fig2_dataset': 'data/training_molecules.csv; data/training_rows.csv',
    'fig3_model_comparison': 'results/benchmark/model_comparison.csv; results/benchmark/mpnn_comparison.csv',
    'fig4_parity': 'results/oof_predictions.csv',
    'fig6_external_pooling': 'results/external_predictions.csv; results/benchmark/data_variants.csv',
    'fig_uncertainty_learning': 'results/benchmark/uncertainty_oof.csv; results/summary.json (learning_curve)',
    'figS3_class_bias': 'results/benchmark/cv_by_class.csv; results/benchmark/model_comparison.csv',
    'toc_graphic': 'schematic (no data)',
}


def tag(artist, names):
    """Attach molecule names to a scatter collection (stored as a Python attribute; not drawn)."""
    setattr(artist, LABELS, [str(n) for n in names])
    return artist


def _hex(c):
    try:
        return to_hex(c, keep_alpha=False)
    except Exception:
        return ''


def _clean(t):
    """Readable text from matplotlib mathtext: '$\\bf{a}$  Title' -> 'a  Title'."""
    t = re.sub(r'\\(bf|mathrm|it|rm)\{([^}]*)\}', r'\2', t or '')
    return t.replace('$', '').replace('\\', '').replace('{', '').replace('}', '').strip()


def _ticks(ax, which):
    loc = getattr(ax, f'get_{which}ticks')()
    lab = [_clean(t.get_text()) for t in getattr(ax, f'get_{which}ticklabels')()]
    return loc, lab


def _nearest_label(v, loc, lab):
    if len(loc) == 0 or not any(lab):
        return ''
    i = int(np.argmin(np.abs(np.asarray(loc) - v)))
    return lab[i] if abs(loc[i] - v) <= 0.5 else ''


def record(fig, name):
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    w, h = fig.get_size_inches()
    panels, data = [], []
    axes = [a for a in fig.axes if a.get_visible()]
    for i, ax in enumerate(axes, 1):
        ttl = _clean(ax.get_title(loc='left') or ax.get_title())
        is_cbar = ax.get_label() == '<colorbar>'
        pid = f'{i}' + (' (colour bar)' if is_cbar else '')
        xl, xlab = _ticks(ax, 'x'); yl, ylab = _ticks(ax, 'y')
        pos = ax.get_position()
        panels.append({'figure': name, 'panel': pid, 'title': ttl, 'x_label': _clean(ax.get_xlabel()),
                       'y_label': _clean(ax.get_ylabel()), 'x_min': ax.get_xlim()[0], 'x_max': ax.get_xlim()[1],
                       'y_min': ax.get_ylim()[0], 'y_max': ax.get_ylim()[1], 'x_scale': ax.get_xscale(),
                       'y_scale': ax.get_yscale(), 'x_ticks': '; '.join(f'{v:g}' for v in xl),
                       'x_tick_labels': '; '.join(xlab), 'y_ticks': '; '.join(f'{v:g}' for v in yl),
                       'y_tick_labels': '; '.join(ylab), 'aspect': str(ax.get_aspect()),
                       'left_frac': round(pos.x0, 4), 'bottom_frac': round(pos.y0, 4),
                       'width_frac': round(pos.width, 4), 'height_frac': round(pos.height, 4),
                       'legend': '; '.join(_clean(t.get_text()) for t in (ax.get_legend().get_texts() if ax.get_legend() else []))})
        base = {'figure': name, 'panel': pid, 'panel_title': ttl}
        series = 0
        for art in ax.get_children():
            if not art.get_visible():
                continue
            lab = art.get_label() if hasattr(art, 'get_label') else ''
            lab = lab if isinstance(lab, str) else ''
            lab = '' if lab.startswith('_') else _clean(lab)
            if isinstance(art, PathCollection):
                series += 1
                off = art.get_offsets()
                if len(off) == 0:
                    continue
                names = getattr(art, LABELS, None)
                fc = art.get_facecolors(); ec = art.get_edgecolors(); sz = art.get_sizes()
                for j, (x, y) in enumerate(np.asarray(off)):
                    data.append({**base, 'element': 'scatter point', 'series': series, 'series_label': lab,
                                 'item': names[j] if names and j < len(names) else '', 'x': x, 'y': y,
                                 'color': _hex(fc[j % len(fc)]) if len(fc) else '',
                                 'edge_color': _hex(ec[j % len(ec)]) if len(ec) else '',
                                 'marker_size_pt2': sz[j % len(sz)] if len(sz) else ''})
            elif isinstance(art, Line2D):
                xd, yd = art.get_xdata(), art.get_ydata()
                if len(xd) == 0:
                    continue
                series += 1
                for x, y in zip(np.asarray(xd, float), np.asarray(yd, float)):
                    data.append({**base, 'element': 'line', 'series': series, 'series_label': lab, 'x': x, 'y': y,
                                 'color': _hex(art.get_color()), 'line_style': art.get_linestyle(),
                                 'line_width': art.get_linewidth(), 'marker': str(art.get_marker())})
            elif isinstance(art, Rectangle) and art is not ax.patch:
                if art.get_width() == 0 and art.get_height() == 0:
                    continue
                x0, y0, bw, bh = art.get_x(), art.get_y(), art.get_width(), art.get_height()
                horiz = abs(bw) > 0 and abs(bh) < 1.0 and len(ylab) and any(ylab)
                cat = _nearest_label(y0 + bh / 2, yl, ylab) if horiz else _nearest_label(x0 + bw / 2, xl, xlab)
                data.append({**base, 'element': 'bar', 'series_label': lab, 'item': cat,
                             'x': x0, 'y': y0, 'width': bw, 'height': bh,
                             'value': (x0 + bw) if horiz else (y0 + bh), 'color': _hex(art.get_facecolor())})
            elif isinstance(art, AxesImage) and np.asarray(art.get_array()).ndim == 3:
                for lab in getattr(art, LABELS, []) or ['image']:
                    data.append({**base, 'element': 'structure drawing', 'item': lab})
            elif isinstance(art, AxesImage):
                A = np.asarray(art.get_array())
                vmin, vmax = art.get_clim()
                cmap = art.get_cmap().name
                for r in range(A.shape[0]):
                    for c in range(A.shape[1]):
                        data.append({**base, 'element': 'heatmap cell', 'row': _nearest_label(r, yl, ylab) or r,
                                     'column': _nearest_label(c, xl, xlab) or c, 'value': A[r, c],
                                     'colormap': cmap, 'color_min': vmin, 'color_max': vmax})
            elif isinstance(art, LineCollection):
                series += 1
                for seg in art.get_segments():
                    seg = np.asarray(seg)
                    if len(seg) >= 2:
                        data.append({**base, 'element': 'error bar / segment', 'series': series,
                                     'x': seg[0, 0], 'y': seg[0, 1], 'x_end': seg[-1, 0], 'y_end': seg[-1, 1],
                                     'color': _hex(art.get_colors()[0]) if len(art.get_colors()) else ''})
            elif isinstance(art, PolyCollection):
                for p in art.get_paths():
                    v = p.vertices
                    data.append({**base, 'element': 'shaded band', 'x': v[:, 0].min(), 'x_end': v[:, 0].max(),
                                 'y': v[:, 1].min(), 'y_end': v[:, 1].max(),
                                 'color': _hex(art.get_facecolor()[0]) if len(art.get_facecolor()) else ''})
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                x, y = t.get_position()
                data.append({**base, 'element': 'text', 'item': _clean(t.get_text()).replace('\n', ' | '),
                             'x': x, 'y': y, 'color': _hex(t.get_color()), 'font_size': t.get_fontsize()})
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            x, y = t.get_position()
            data.append({'figure': name, 'panel': 'figure', 'element': 'text', 'item': _clean(t.get_text()),
                         'x': x, 'y': y, 'color': _hex(t.get_color()), 'font_size': t.get_fontsize()})
    for lg in fig.legends:
        data.append({'figure': name, 'panel': 'figure', 'element': 'legend',
                     'item': '; '.join(_clean(t.get_text()) for t in lg.get_texts())})
    FIGS[name] = {'info': {'figure': name, 'width_cm': round(w * 2.54, 2), 'height_cm': round(h * 2.54, 2),
                           'n_panels': len(axes), 'source_files': SOURCES.get(name, '')},
                  'panels': panels, 'data': data}


README = [
    ('Figures', 'One row per figure: size in cm, number of panels (axes, including colour bars), output file names, '
                'dpi, fonts and the result files the figure is drawn from.'),
    ('Panels', 'One row per panel: title, axis labels, axis ranges and scales, tick positions and labels, legend '
               'entries and the panel position as a fraction of the figure (left, bottom, width, height).'),
    ('Settings', 'Every setting of make_figures.py used for this run (pass the same values with --config to redraw).'),
    ('Data_<figure>', 'Every plotted value, read back from the drawn figure. element = scatter point, line, bar, '
                      'heatmap cell, error bar / segment, shaded band, text or legend. item = molecule name for '
                      'points, category for bars, the text for annotations. Bars: x, y = corner, width, height, '
                      'value = bar end. Heatmap: row, column, value, colormap and colour range. Colours are hex codes. '
                      'Values are log10 kp (kp in s^-1) or MAE in log10 units unless the axis label says otherwise.'),
]


def write_workbook(path, cfg=None, manuscript_names=None):
    if not FIGS:
        return None
    cfg = cfg or {}
    info = []
    for n, f in FIGS.items():
        r = dict(f['info'])
        r['manuscript_file'] = (manuscript_names or {}).get(n, '')
        r['formats'] = ', '.join(cfg.get('formats', []))
        r['dpi'] = cfg.get('dpi', '')
        r['font_family'] = cfg.get('font_family', '')
        r['font_size_pt'] = cfg.get('font_size', '')
        r['style'] = cfg.get('style', ''); r['palette'] = cfg.get('palette', '')
        info.append(r)
    settings = pd.DataFrame([{'setting': k, 'value': str(v)} for k, v in cfg.items()])
    with pd.ExcelWriter(path, engine='openpyxl') as xw:
        pd.DataFrame(README, columns=['sheet', 'contents']).to_excel(xw, sheet_name='README', index=False)
        pd.DataFrame(info).to_excel(xw, sheet_name='Figures', index=False)
        pd.DataFrame([p for f in FIGS.values() for p in f['panels']]).to_excel(xw, sheet_name='Panels', index=False)
        settings.to_excel(xw, sheet_name='Settings', index=False)
        order = ['figure', 'panel', 'panel_title', 'element', 'series', 'series_label', 'item', 'row', 'column',
                 'x', 'y', 'x_end', 'y_end', 'width', 'height', 'value', 'color', 'edge_color', 'marker',
                 'marker_size_pt2', 'line_style', 'line_width', 'font_size', 'colormap', 'color_min', 'color_max']
        for n, f in FIGS.items():
            d = pd.DataFrame(f['data'])
            if d.empty:
                d = pd.DataFrame([{'figure': n, 'element': 'none', 'item': 'schematic drawing, no plotted data'}])
            d = d[[c for c in order if c in d.columns] + [c for c in d.columns if c not in order]]
            d.to_excel(xw, sheet_name=f'Data_{n}'[:31], index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = 'A2'
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
    return path
