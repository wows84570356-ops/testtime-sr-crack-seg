"""Main-text LSU figure (component recall/precision by altitude) and Supplementary Figure S1 (precision-recall curves).

    python scripts/make_fig_lsu.py [--results results] [--out figures_out]

- fig9_lsu_altitude.pdf/.png
  (a,b,d,e) component recall / precision vs altitude: native, bicubic, SwinIR-S (DMNet within 0.7 points; caption);
            mean of three seeds with +-1 seed SD bands.
  (c,f)     SwinIR-S minus bicubic: dR and dP (+- seed SD), -2-point line, filled markers where the rule is met;
            light bars: run-level 95% bootstrap intervals of the altitude bands with >= 3 runs (30-40 m, 45 m, 50-100 m).
- fig_lsu_pr_1113.pdf/.png (Figure S1)  component PR curves (thresholds 0.1-0.9) for 30-40 m, 45 m, 50-100 m.
Data: data/maintext_counts_by_altitude.csv (the counts of the main text), results_u2.json (intervals), results_u5.json (PR).
Style: 183 mm wide, smallest text 6.5 pt, black-and-white legible (line style + marker); the Arial font is used if installed."""
import argparse
import csv
import json
import os
import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ap = argparse.ArgumentParser()
_ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
_ap.add_argument('--out', default=os.path.join(ROOT, 'figures_out'))
_args = _ap.parse_args()
REV, FIG = _args.results, _args.out
os.makedirs(FIG, exist_ok=True)
ARM_OF = {('native', '1'): 'native', ('bicubic', '2'): 'bic2', ('swinir_s', '2'): 'sir2', ('dmnet', '2'): 'ldm2',
          ('bicubic', '3'): 'bic3', ('swinir_s', '3'): 'sir3', ('dmnet', '3'): 'ldm3'}


def maintext_counts():
    """data/maintext_counts_by_altitude.csv -> {seed: {arm: {'UAV_<alt>m': {gc, gh, pc, ph}}}}"""
    P = {}
    with open(os.path.join(ROOT, 'data', 'maintext_counts_by_altitude.csv'), encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            arm = ARM_OF.get((r['input'], r['scale']))
            if arm is None:
                continue
            P.setdefault(f"s{r['seed']}", {}).setdefault(arm, {})[f"UAV_{r['altitude_m']}m"] = dict(
                gc=int(r['gt_components']), gh=int(r['gt_detected']), pc=int(r['pred_components']), ph=int(r['pred_true']))
    return P


MM = 1 / 25.4; FULL = 183 * MM
INK, INK2, GRID, SHADE = '#0b0b0b', '#52514e', '#e1e0d9', '#f3f2ee'
C_BIC, C_SR, C_DP = '#7a7975', '#2a78d6', '#d0561f'
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.labelcolor': INK, 'text.color': INK, 'axes.titlepad': 3,
    'legend.handletextpad': 0.5, 'legend.columnspacing': 1.4, 'legend.borderaxespad': 0.2,
    'pdf.fonttype': 42, 'savefig.dpi': 300,
})
SER = [('native', 'Native resolution', INK, '-', 's', INK),
       ('bic', 'Bicubic', C_BIC, (0, (4, 2)), 'o', 'white'),
       ('sir', 'SwinIR-S', C_SR, '-', '^', C_SR)]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight', pad_inches=0.03)
    fig.savefig(os.path.join(FIG, name + '.png'), bbox_inches='tight', pad_inches=0.03)
    plt.close(fig); print('saved', name)


def tag(ax, t, x=-0.16):
    ax.text(x, 1.0, t, transform=ax.transAxes, fontweight='bold', fontsize=8, ha='right', va='bottom')


def fig_altitude():
    P = maintext_counts()
    U2 = json.load(open(os.path.join(REV, 'results_u2.json'), encoding='utf-8'))['U2']
    seeds = sorted(P)
    alts = [15, 20, 25, 30, 35, 40, 45, 50, 75, 100]
    xpos = np.array([i if a <= 50 else i + 1.0 for i, a in enumerate(alts)], float)
    i50 = alts.index(50); segs = (slice(0, i50 + 1), slice(i50 + 1, None))
    X = dict(zip(alts, xpos))

    def ps(arm, a, m):
        q = [P[s][arm][f'UAV_{a}m'] for s in seeds]
        return np.array([(x['gh'] / x['gc'] if m == 'R' else x['ph'] / max(x['pc'], 1)) * 100 for x in q])

    fig, axs = plt.subplots(2, 3, figsize=(FULL * 0.955, 112 * MM), sharex=True)
    for r, sc in enumerate((2, 3)):
        for c, (m, ttl) in enumerate((('R', 'Component recall (%)'), ('P', 'Component precision (%)'))):
            ax = axs[r, c]; ax.grid(axis='y', color=GRID, lw=0.4, zorder=0); ax.set_axisbelow(True)
            ax.axvspan(xpos[i50] - 0.5, xpos[-1] + 0.5, color=SHADE, zorder=0, lw=0)
            for key, lab, col, ls, mk, fc in SER:
                arm = 'native' if key == 'native' else f'{key}{sc}'
                v = np.array([ps(arm, a, m) for a in alts]); mu = v.mean(1); sd = v.std(1, ddof=1)
                for sg in segs:
                    ax.fill_between(xpos[sg], (mu - sd)[sg], (mu + sd)[sg], color=col, alpha=0.15, lw=0, zorder=2)
                    ax.plot(xpos[sg], mu[sg], color=col, ls=ls, lw=1.0, marker=mk, ms=3.4, mfc=fc, mec=col, mew=0.8, zorder=4)
            ax.set_ylim(0, 85 if m == 'R' else 80); ax.set_ylabel(ttl)
            ax.set_title(f"{ttl.split(' (')[0]}, ×{sc}", loc='left', fontweight='bold')
        ax = axs[r, 2]; ax.grid(axis='y', color=GRID, lw=0.4, zorder=0); ax.set_axisbelow(True)
        ax.axhline(0, color=INK2, lw=0.6, zorder=1)
        ax.axhline(-2, color=C_DP, lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
        for band, a0, a1 in (('30–40 m', 30, 40), ('45 m', 45, 45), ('≥50 m', 50, 100)):
            d = U2[f'{band}|x{sc}|sir']
            x0, x1 = X[a0] - 0.38, X[a1] + 0.38
            for key, col in (('ci_chunk_dR', C_SR), ('ci_chunk_dP', C_DP)):
                lo, hi = d[key]
                ax.add_patch(plt.Rectangle((x0, lo), x1 - x0, hi - lo, color=col, alpha=0.22, lw=0, zorder=1.5))
        dR, sR, dP, sP, ok = [], [], [], [], []
        for a in alts:
            R1, R0 = ps(f'sir{sc}', a, 'R'), ps(f'bic{sc}', a, 'R'); P1, P0 = ps(f'sir{sc}', a, 'P'), ps(f'bic{sc}', a, 'P')
            r_, p_ = R1 - R0, P1 - P0
            dR.append(r_.mean()); sR.append(r_.std(ddof=1)); dP.append(p_.mean()); sP.append(p_.std(ddof=1))
            ok.append(bool(r_.mean() > r_.std(ddof=1) and r_.mean() > 0 and p_.mean() >= -2))
        dR, sR, dP, sP, ok = map(np.array, (dR, sR, dP, sP, ok))
        for sg in segs:
            ax.plot(xpos[sg], dR[sg], color=C_SR, lw=1.0, zorder=4)
            ax.plot(xpos[sg], dP[sg], color=C_DP, lw=1.0, ls=(0, (4, 2)), zorder=4)
            ax.errorbar(xpos[sg], dR[sg], yerr=sR[sg], color=C_SR, ls='', elinewidth=0.6, capsize=0, zorder=4)
            ax.errorbar(xpos[sg], dP[sg], yerr=sP[sg], color=C_DP, ls='', elinewidth=0.6, capsize=0, zorder=4)
        ax.plot(xpos, dR, ls='', marker='o', ms=3.6, mfc='white', mec=C_SR, mew=0.9, zorder=5)
        ax.plot(xpos[ok], dR[ok], ls='', marker='o', ms=3.6, mfc=C_SR, mec=C_SR, mew=0.9, zorder=6)
        ax.plot(xpos, dP, ls='', marker='s', ms=3.2, mfc='white', mec=C_DP, mew=0.9, zorder=5)
        ax.set_ylim(-11, 16); ax.set_yticks(np.arange(-10, 16, 5))
        ax.set_ylabel('SwinIR-S − bicubic (points)')
        ax.set_title(f'SwinIR-S minus bicubic, ×{sc}', loc='left', fontweight='bold')
    for ax in axs.ravel():
        ax.set_xticks(xpos, [str(a) for a in alts]); ax.set_xlim(xpos[0] - 0.5, xpos[-1] + 0.5)
        xb = (xpos[i50] + xpos[i50 + 1]) / 2
        kw = dict(transform=ax.get_xaxis_transform(), color=INK2, lw=0.6, clip_on=False, zorder=10)
        for d in (-0.1, 0.1):
            ax.plot([xb + d - 0.07, xb + d + 0.07], [-0.025, 0.025], **kw)
    for ax in axs[1]:
        ax.set_xlabel('Flight altitude (m)')
    for k, ax in enumerate(axs.ravel()):
        tag(ax, 'abcdef'[k])
    fig.tight_layout(h_pad=1.4, w_pad=1.6, rect=(0, 0, 1, 0.885))
    p0, p1, p2 = axs[0, 0].get_position(), axs[0, 1].get_position(), axs[0, 2].get_position()
    h = [(Patch(color=col, alpha=0.15, lw=0), Line2D([], [], color=col, ls=ls, lw=1.0, marker=mk, ms=3.4, mfc=fc, mec=col, mew=0.8))
         for _, _, col, ls, mk, fc in SER] + [Patch(color=SHADE)]
    l = [s[1] for s in SER] + ['50 m and above']
    from matplotlib.legend_handler import HandlerTuple
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=((p0.x0 + p1.x1) / 2, 1.0),
               handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, handlelength=2.6)
    h2 = [Line2D([], [], color=C_SR, lw=1.0, marker='o', ms=3.6, mfc=C_SR, mec=C_SR),
          Line2D([], [], color=C_SR, lw=1.0, marker='o', ms=3.6, mfc='white', mec=C_SR),
          Line2D([], [], color=C_DP, lw=1.0, ls=(0, (4, 2)), marker='s', ms=3.2, mfc='white', mec=C_DP),
          Line2D([], [], color=C_DP, lw=0.7, ls=(0, (1.5, 1.5))),
          (Patch(color=C_SR, alpha=0.22, lw=0), Patch(color=C_DP, alpha=0.22, lw=0))]
    l2 = ['Recall change, rule met', 'Recall change, rule not met', 'Precision change', 'Precision margin (−2 points)', 'Band 95% interval (runs)']
    fig.legend(h2, l2, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=((p2.x0 + p2.x1) / 2 - 0.02, 1.0),
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, handlelength=2.6, columnspacing=0.9)
    save(fig, 'fig9_lsu_altitude')


def fig_pr():
    U5 = json.load(open(os.path.join(REV, 'results_u5.json'), encoding='utf-8'))
    S = [('native', 'Native resolution', INK, '-', 's', INK),
         ('bic2', 'Bicubic ×2', C_BIC, (0, (4, 2)), 'o', 'white'),
         ('sir2', 'SwinIR-S ×2', C_SR, (0, (4, 2)), '^', 'white'),
         ('bic3', 'Bicubic ×3', C_BIC, '-', 'o', C_BIC),
         ('sir3', 'SwinIR-S ×3', C_SR, '-', '^', C_SR)]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 62 * MM))
    for k, (band, ttl) in enumerate((('30–40 m', '30–40 m'), ('45 m', '45 m'), ('≥50 m', '50–100 m'))):
        d = U5[band]; ax = axs[k]; ax.grid(color=GRID, lw=0.4, zorder=0); ax.set_axisbelow(True)
        for key, lab, col, ls, mk, fc in S:
            ax.plot(d[key]['R'], d[key]['P'], color=col, ls=ls, lw=1.0, marker=mk, ms=3.0, mfc=fc, mec=col, mew=0.8, zorder=3)
            ax.plot(d[key]['R'][4], d[key]['P'][4], ls='', marker=mk, ms=6.0, mfc='none', mec=col, mew=0.9, zorder=4)
        ax.set_title(f'{ttl} ({d["n_images"]} images)', loc='left', fontweight='bold')
        ax.set_xlabel('Component recall (%)')
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True)); tag(ax, 'abc'[k], x=-0.12)
    axs[0].set_ylabel('Component precision (%)')
    fig.tight_layout(w_pad=1.6, rect=(0, 0, 1, 0.86))
    h = [Line2D([], [], color=col, ls=ls, lw=1.0, marker=mk, ms=3.0, mfc=fc, mec=col, mew=0.8) for _, _, col, ls, mk, fc in S] + \
        [Line2D([], [], ls='', marker='o', ms=6.0, mfc='none', mec=INK2, mew=0.9)]
    l = [s[1] for s in S] + ['Threshold 0.5']
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.87), handlelength=2.6)
    save(fig, 'fig_lsu_pr_1113')


if __name__ == '__main__':
    fig_altitude(); fig_pr()
