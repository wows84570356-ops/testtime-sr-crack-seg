"""Main-text table of the UAV test data (tab_lsu_data.tex) from data/test_images.csv.

    python scripts/make_tab_lsu_data.py [--out tab_lsu_data.tex]
"""
import argparse
import collections
import statistics
from pathlib import Path

import lsu_common as C

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(C.ROOT / 'tab_lsu_data.tex'))
args = ap.parse_args()

rows = C.read('test_images.csv')
by = collections.defaultdict(list)
for r in rows:
    by[int(r['altitude_m'])].append(r)
SHORT = {'DJI FC8482': 'DJI', 'Parrot AnafiUSA': 'Parrot'}


def camera(L):
    kinds = collections.Counter((r['source'], r['camera_exif'], r['width_px'], r['height_px']) for r in L)
    if len(kinds) == 1:
        src, cam, w, h = next(iter(kinds))
        name = SHORT[cam] if src == 'photo' else 'video'
        return f'{name}, ${w}\\times{h}$'
    return '; '.join(f"{SHORT[cam] if src == 'photo' else 'video'} ({n})" for (src, cam, w, h), n in sorted(kinds.items(), key=lambda t: t[0][0]))


body, tot = [], collections.Counter()
for a in sorted(by):
    L = by[a]
    g = [float(r['gsd_mm_per_px']) for r in L if r['gsd_mm_per_px']]
    mixed = len({r['source'] for r in L}) > 1
    gsd = '--' if not g else f'{statistics.median(g):.1f}' + ('$^{a}$' if mixed else '')
    n_runs = len({r['run_id'] for r in L})
    n_reg = sum(int(r['n_regions']) for r in L)
    n_gt = sum(int(r['gt_components']) for r in L)
    tot.update(images=len(L), runs=n_runs, regions=n_reg, gt=n_gt)
    body.append(f'{a} & {len(L)} & {camera(L)} & {n_runs} & {n_reg:,} & {n_gt:,} & {gsd} \\\\')

tex = r"""\begin{table}[!htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\caption{Test data of the UAV evaluation (official LSU test split)}
\label{tab:lsudata}
\begin{threeparttable}
\begin{tabular}{@{}rrlrrrl@{}}
\toprule
\hh{Altitude\\(m)} & Images & \hh{Camera and\\image size (px)} & \hh{Consecutive\\runs} & Regions & \hh{Ground-truth\\components} & \hh{GSD\\(mm/px)} \\
\midrule
""" + '\n'.join(body) + f"""
\\midrule
Total & {tot['images']} & & {tot['runs']} & {tot['regions']:,} & {tot['gt']:,} & \\\\
""" + r"""\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item[] Consecutive runs: groups of consecutively numbered images that the official split assigns as a whole to the test set. Regions: non-overlapping $576\times576$ regions scored in this study. Ground-truth components are counted per region. GSD: ground sampling distance estimated from the nominal altitude and the 35\,mm-equivalent focal length in the image metadata; video: video frames, which carry no metadata, and no estimate is given. $^{a}$Parrot images only.
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
Path(args.out).write_text(tex, encoding='utf-8')
print('wrote', Path(args.out).name)
