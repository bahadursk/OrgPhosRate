"""Figure 1: schematic of the OrgPhosRate workflow (data -> representations -> models -> validation -> prediction).

The drawing works in millimetre-like units on one axes (x 0-180, y 0-80). Structures are drawn with RDKit; the
small parity plot uses the grouped-CV predictions of the released model.
"""
from io import BytesIO

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

DEFAULTS = dict(
    file_name='Figure1_workflow',
    width_cm=18.0, height_cm=8.6,
    heading_size=9.5, text_size=7.5, small_size=7.0, equation_size=8.5,
    headings=['1  Curated data', '2  Representations', '3  Seven models', '4  Validation', '5  Prediction'],
    heading_colours=['#257de0', '#f47230', '#00b894', '#c98a00', '#6a4ce2'],
    panel_fill=['#eef5fd', '#fef2eb', '#e8f8f3', '#fdf6e3', '#f0edfc'],
    columns=[(0, 38), (41, 77), (80, 113), (116, 148), (151, 180)],   # x range of each panel
    panel_bottom=0, panel_top=70, heading_y=75,
    equation='$k_\\mathrm{p} = \\Phi_\\mathrm{p}\\,/\\,(\\Phi_\\mathrm{isc}\\,\\tau_\\mathrm{p})$',
    data_note='{papers} papers · {structures} emitters\n{classes} molecular classes',
    descriptor_label='physics descriptors ({n_desc})',
    descriptor_note='heavy atoms, ΣZ⁴,\nn–π* centres, π-core',
    fingerprint_label='Morgan fingerprint',
    graph_label='molecular graph',
    model_lines=['ridge · SVR · GP', 'random forest', 'extra trees · LightGBM', 'D-MPNN'],
    ensemble_label='tree ensemble → mean',
    cv_label='grouped 5-fold CV',
    loco_label='leave one class out',
    external_label='77 K external test ({external_molecules})',
    prediction_label='log $k_\\mathrm{p}$\nfrom SMILES',
    prediction_note='+ domain\nwarnings',
    parity_title='grouped CV',
    structure_image_px=(600, 340), bond_width=2,
    text_colour='#191919', second_colour='#555555', arrow_colour='#555555',
)


def structure_png(smi, size=(600, 340), bond_width=2):
    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    m = Chem.MolFromSmiles(smi)
    dr = rdMolDraw2D.MolDraw2DCairo(*size)
    o = dr.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = bond_width
    o.padding = 0.04
    rdMolDraw2D.PrepareAndDrawMolecule(dr, m)
    dr.FinishDrawing()
    return np.asarray(Image.open(BytesIO(dr.GetDrawingText())).convert('RGBA'))


def _image(ax, img, xc, yc, max_w, max_h, label=None):
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h)
    W, H = w * s, h * s
    im = ax.imshow(img, extent=[xc - W / 2, xc + W / 2, yc - H / 2, yc + H / 2], interpolation='lanczos', zorder=3)
    if label:
        setattr(im, '_orgphosrate_labels', [label])  # read by figure_metadata.py; not drawn


def _arrow(ax, x0, x1, y, colour, lw=1.3):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=11, color=colour, lw=lw, zorder=4))


def _tree(ax, x, y, w, h, colour, edge):
    """A small binary decision tree with root at (x, y) and depth 2."""
    pts = [(x, y)]
    lv1 = [(x - w / 4, y - h / 2), (x + w / 4, y - h / 2)]
    lv2 = [(x - 3 * w / 8, y - h), (x - w / 8, y - h), (x + w / 8, y - h), (x + 3 * w / 8, y - h)]
    for a in lv1:
        ax.plot([x, a[0]], [y, a[1]], color=edge, lw=0.9, zorder=3)
    for i, b in enumerate(lv2):
        a = lv1[i // 2]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=edge, lw=0.9, zorder=3)
    for (px, py) in pts + lv1:
        ax.scatter([px], [py], s=16, c=colour, edgecolors=edge, linewidths=0.6, zorder=4)
    for (px, py) in lv2:
        ax.add_patch(Rectangle((px - 0.9, py - 0.9), 1.8, 1.8, fc='white', ec=edge, lw=0.6, zorder=4))


def draw_workflow(ax, S, numbers, examples, parity, class_colours):
    """Draw Figure 1 on ax. examples: DataFrame label, smiles, log10_kp, class_group.
    parity: DataFrame log10_kp, pred_grouped_cv, class_group."""
    T, T2 = S['text_colour'], S['second_colour']
    ax.set_xlim(0, 180); ax.set_ylim(0, 80); ax.set_aspect('equal'); ax.axis('off')
    yb, yt = S['panel_bottom'], S['panel_top']
    for i, ((x0, x1), head) in enumerate(zip(S['columns'], S['headings'])):
        ax.add_patch(FancyBboxPatch((x0, yb), x1 - x0, yt - yb, boxstyle='round,pad=0,rounding_size=2.2',
                                    fc=S['panel_fill'][i], ec=S['heading_colours'][i], lw=1.1, zorder=1))
        ax.text(x0 + 1, S['heading_y'], head, fontsize=S['heading_size'], fontweight='bold', color=S['heading_colours'][i],
                va='center', ha='left')
        if i < len(S['columns']) - 1:
            _arrow(ax, x1 + 0.3, S['columns'][i + 1][0] - 0.3, (yb + yt) / 2, S['arrow_colour'])
    fmt = dict(numbers)

    # 1 data: equation, three emitters, counts
    (x0, x1) = S['columns'][0]; xc = (x0 + x1) / 2
    ax.text(xc, 64.5, S['equation'], fontsize=S['equation_size'], ha='center', va='center', color=T)
    ys = [52, 35.5, 19]
    for y, (_, r) in zip(ys, examples.iterrows()):
        _image(ax, structure_png(r.smiles, S['structure_image_px'], S['bond_width']), xc, y + 2.3, 32, 11.5,
               label=f'{r.label} | {r.smiles} | log10 kp = {r.log10_kp:.2f}')
        v = f'{r.log10_kp:+.1f}'.replace('-', '−')
        ax.text(xc + 2.2, y - 5.6, r.label, fontsize=S['small_size'], color=class_colours.get(r.class_group, T),
                fontweight='bold', ha='right', va='center')
        ax.text(xc + 3.6, y - 5.6, f'log $k_\\mathrm{{p}}$ {v}', fontsize=S['small_size'], color=T, ha='left', va='center')
    ax.text(xc, 4.5, S['data_note'].format(**fmt), fontsize=S['small_size'], ha='center', va='center', color=T2, linespacing=1.3)

    # 2 representations: descriptor vector, fingerprint bits, molecular graph
    (x0, x1) = S['columns'][1]; xc = (x0 + x1) / 2
    rng = np.random.default_rng(3)
    ax.text(x0 + 2, 64, S['descriptor_label'].format(**fmt), fontsize=S['text_size'], color=T, va='center')
    vals = rng.uniform(0.15, 0.95, 12)
    for k, v in enumerate(vals):
        ax.add_patch(Rectangle((x0 + 2 + k * 2.7, 57.5), 2.5, 3.6, fc=(0.96, 0.45 * (1 - v) + 0.3, 0.19 + 0.3 * (1 - v)),
                               ec='white', lw=0.4, zorder=3))
    ax.text(x0 + 2, 52.5, S['descriptor_note'], fontsize=S['small_size'], color=T2, va='center', linespacing=1.2)
    ax.text(x0 + 2, 43, S['fingerprint_label'], fontsize=S['text_size'], color=T, va='center')
    bits = rng.random(16) < 0.3
    for k, b in enumerate(bits):
        ax.add_patch(Rectangle((x0 + 2 + k * 2.0, 36.5), 1.8, 3.6, fc=T if b else 'white', ec=T2, lw=0.4, zorder=3))
    ax.text(x0 + 2, 31, S['graph_label'], fontsize=S['text_size'], color=T, va='center')
    ang = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
    cx, cy, rr = x0 + 14, 18.5, 5.0
    P = [(cx + rr * np.cos(a), cy + rr * np.sin(a)) for a in ang]
    extra = [(P[0][0] + 5.5, P[0][1] + 2.5), (P[3][0] - 5.5, P[3][1] - 2.5), (P[0][0] + 11, P[0][1])]
    edges = [(P[i], P[(i + 1) % 6]) for i in range(6)] + [(P[0], extra[0]), (P[3], extra[1]), (extra[0], extra[2])]
    for a, b in edges:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=T2, lw=1.0, zorder=3)
    for k, p in enumerate(P + extra):
        c = '#f47230' if k == 6 else '#257de0' if k == 8 else 'white'
        ax.scatter([p[0]], [p[1]], s=22, c=c, edgecolors=T2, linewidths=0.8, zorder=4)

    # 3 models: tree ensemble sketch and model list
    (x0, x1) = S['columns'][2]; xc = (x0 + x1) / 2
    for k, dx in enumerate((-11, 0, 11)):
        _tree(ax, xc + dx, 62, 9.5, 11, '#00b894', T2)
    ax.text(xc + 16.2, 56.5, '…', fontsize=S['text_size'], color=T2, ha='center', va='center')
    ax.text(xc, 46.5, S['ensemble_label'], fontsize=S['small_size'], color=T, ha='center', va='center')
    for j, line in enumerate(S['model_lines']):
        ax.text(xc, 38 - j * 4.6, line, fontsize=S['text_size'], color=T, ha='center', va='center')
    # tiny neural network icon for the D-MPNN
    lay = [(xc - 7, [8, 13]), (xc, [5.5, 10.5, 15.5]), (xc + 7, [10.5])]
    for (xa, ya), (xb, yb_) in zip(lay[:-1], lay[1:]):
        for a in ya:
            for b in yb_:
                ax.plot([xa, xb], [a, b], color=T2, lw=0.5, zorder=3)
    for xl, yl in lay:
        ax.scatter([xl] * len(yl), yl, s=16, c='white', edgecolors='#00b894', linewidths=0.9, zorder=4)

    # 4 validation: grouped CV folds, leave one class out, external set
    (x0, x1) = S['columns'][3]
    ax.text(x0 + 2, 64, S['cv_label'], fontsize=S['small_size'], color=T, va='center')
    for k in range(5):
        ax.add_patch(Rectangle((x0 + 2 + k * 5.6, 56), 5.2, 4.2, fc='#f47230' if k == 2 else '#257de0', ec='white', lw=0.5, zorder=3))
    ax.text(x0 + 2, 47, S['loco_label'], fontsize=S['small_size'], color=T, va='center')
    cols = list(class_colours.values())[:7]
    for k, c in enumerate(cols):
        held = k == 5
        ax.add_patch(Rectangle((x0 + 2 + k * 4.0, 38.5), 3.6, 4.2, fc='white' if held else c, ec=c, lw=1.3 if held else 0.5,
                               hatch='////' if held else None, zorder=3))
    ax.text(x0 + 2, 30, S['external_label'].format(**fmt), fontsize=S['small_size'], color=T, va='center')
    for k in range(4):
        ax.add_patch(Rectangle((x0 + 2 + k * 5.6, 21.5), 5.2, 4.2, fc='#257de0', ec='white', lw=0.5, zorder=3))
    ax.add_patch(Rectangle((x0 + 2 + 4 * 5.6 + 1.5, 21.5), 5.2, 4.2, fc='#00b894', ec='white', lw=0.5, zorder=3))
    for k, (lab, c) in enumerate([('training', '#257de0'), ('test', '#f47230'), ('77 K', '#00b894')]):
        yk = 13 - k * 4.2
        ax.add_patch(Rectangle((x0 + 2, yk - 1.3), 2.6, 2.6, fc=c, ec='none', zorder=3))
        ax.text(x0 + 6, yk, lab, fontsize=S['small_size'], color=T, va='center')

    # 5 prediction: small parity plot of the released model and the output
    (x0, x1) = S['columns'][4]; xc = (x0 + x1) / 2
    ia = ax.inset_axes([x0 + 4.5, 31, x1 - x0 - 7, x1 - x0 - 7], transform=ax.transData, zorder=5)
    y, p = parity.log10_kp.values, parity.pred_grouped_cv.values
    lo, hi = min(y.min(), p.min()) - 0.3, max(y.max(), p.max()) + 0.3
    ia.plot([lo, hi], [lo, hi], color=T2, lw=0.8, ls='--')
    sc_ = ia.scatter(y, p, s=5, c=[class_colours.get(g, '#9a9a9a') for g in parity.class_group], linewidths=0)
    if 'name' in parity:
        setattr(sc_, '_orgphosrate_labels', [str(n) for n in parity['name']])
    ia.set_xlim(lo, hi); ia.set_ylim(lo, hi); ia.set_xticks([]); ia.set_yticks([])
    ia.set_xlabel('experiment', fontsize=S['small_size'] - 0.5, labelpad=1); ia.set_ylabel('predicted', fontsize=S['small_size'] - 0.5, labelpad=1)
    ia.set_title(S['parity_title'], fontsize=S['small_size'] - 0.5, pad=2, color=T)
    ia.grid(False); ia.set_facecolor('white')
    for sp in ia.spines.values():
        sp.set_visible(True); sp.set_color(T2); sp.set_linewidth(0.6)
    ax.text(xc, 21, S['prediction_label'], fontsize=S['text_size'], color=T, ha='center', va='center')
    ax.text(xc, 8.5, S['prediction_note'], fontsize=S['small_size'], color=T2, ha='center', va='center', linespacing=1.2)
