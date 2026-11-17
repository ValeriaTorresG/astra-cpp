"""
samples (kp_data/subsample_cubicbox.py; astra runs from jobs/run_cubic_subsamples.sbatch):
    1: M_r < -19.3     2: M_r < -20.1     3: M_r < -21.35
astra class of each galaxy = max probability over the completed iterations
(probability/all_completed.npy; ties go to the first class, void < sheet < filament < knot).

disperse (rtojeiro/gqp_dr3_dp/mock_tests/stage_0, one skeleton per sample): the hdf5
catalogs give, for every galaxy of the box in the row order of BGS_box_ph000.fits, the
euclidean (non-periodic) distance to the critical points of the .crits file of the sample,
d_saddle_1 (type 1, walls) and d_nodes (type 3, maxima), and to the filament spines
(d_filament). both point distances are checked on the fly against the .crits file; the
distance to the minima (type 0) is not in the hdf5, so it is computed here the same way.
distances are in units of the mean intergalactic separation l of each sample
(d_abs / d_normalized of the hdf5 files).

each disperse structure goes with one astra class:
    minima - Void    walls - Sheet    filament - Filament    maxima - Knot

figures (one per comparison, one panel per sample):
    confusion_samples   class of the same galaxy in two samples (1-2, 1-3, 2-3)
    fraction_d_<x>      fraction of the galaxies in each astra class vs d_<x> / l
    cdf_d_<x>           cdf of d_<x> / l for the galaxies of each astra class and for all
with <x> = minima, walls, filament, maxima.
"""
import argparse
import json
import time
from pathlib import Path

import fitsio
import h5py
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
matplotlib.rcParams['text.usetex'] = True

from cubic_environment_fractions import CLASSES, COLORS, FIELDS, HERE, completed_summaries

RUNS = Path('/pscratch/sd/v/vtorresg/astra-cpp-runs/cubic')
SUBSAMPLES = Path('/global/cfs/cdirs/desi/users/vtorresg/astra-mocks-kp/data/cubicbox/subsamples')
DISPERSE = Path('/global/cfs/cdirs/desi/users/rtojeiro/gqp_dr3_dp/mock_tests/stage_0/cosmic_web_BGS_box_ph000')
SAMPLES = {1: -19.3, 2: -20.1, 3: -21.35}  # sample: M_r cut, as in kp_data/subsample_cubicbox.py
ALL = 'All'  # label of all the galaxies of a sample, in every figure
ALL_COLOR = '0.3'
# name: (cache column, hdf5 dataset or None (computed here), .crits type or None, axis label, title),
# in the order of the astra class each structure goes with (CLASSES)
DISTANCES = {
    'minima': ('D_MINIMA', None, 0, r'$d_{\rm min}\,/\,\ell$', 'DisPerSE minima'),
    'walls': ('D_WALLS', 'd_saddle_1', 1, r'$d_{\rm wall}\,/\,\ell$', 'DisPerSE walls (saddle-1 points)'),
    'filament': ('D_FILAMENT', 'd_filament', None, r'$d_{\rm fil}\,/\,\ell$', 'DisPerSE filament spines'),
    'maxima': ('D_MAXIMA', 'd_nodes', 3, r'$d_{\rm max}\,/\,\ell$', 'DisPerSE maxima (nodes)'),
}
CACHE_DTYPE = np.dtype([('R_MAG_ABS', '<f4'), ('CLASS', 'u1')] + [(v[0], '<f4') for v in DISTANCES.values()])
QUERY_CHUNK = 5_000_000
N_CHECK = 200_000  # galaxies used to check the hdf5 distances against the .crits points
# same look as the default legend frame
BOX = dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='0.8', alpha=0.8)


def log(msg):
    print('{} {}'.format(time.strftime('%H:%M:%S'), msg), flush=True)


def fmt_n(n):
    return '{:,}'.format(int(n)).replace(',', '{,}')


def tag(s):
    return '{:g}'.format(-SAMPLES[s])  # 19.3, 20.1, 21.35 as in the disperse file names


def label(s):
    return r'$M_r < {:g}$'.format(SAMPLES[s])


def h5_column(path, key):
    """memmap of a contiguous, uncompressed hdf5 dataset (the disperse catalogs are)."""
    with h5py.File(path, 'r') as h:
        d = h[key]
        if d.chunks or d.compression:
            raise ValueError('{}:{} is chunked or compressed'.format(path, key))
        offset, dtype, shape = d.id.get_offset(), d.dtype, d.shape
    return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape)


def astra_classes(s):
    root = RUNS / 'BGS_box_ph000_{}'.format(s)
    prob = np.load(root / 'probability' / 'all_completed.npy', mmap_mode='r')
    if not np.array_equal(prob['TARGETID'], np.arange(1, len(prob) + 1)):
        raise ValueError('{}: TARGETID is not the subsample row + 1'.format(root))
    best = np.zeros(len(prob), dtype=np.uint8)
    pmax = np.array(prob[FIELDS[0]])
    for k, field in enumerate(FIELDS[1:], start=1):
        p = prob[field]
        better = p > pmax
        best[better], pmax[better] = k, p[better]
    return best, len(completed_summaries(root))


def build_cache(s, path):
    cut = np.float32(SAMPLES[s])
    cat = DISPERSE / 'cosmic_web_distance_catalogs'
    f_abs = cat / 'abs_distance_{}.hdf5'.format(tag(s))
    f_norm = cat / 'normalized_distance_{}.hdf5'.format(tag(s))
    f_crits = DISPERSE / 'BGS_box_ph000_2000Mpc_mag_{}.txt.NDnet_s4.up.NDskl.a.crits'.format(tag(s))
    sub = SUBSAMPLES / 'BGS_box_ph000_{}.fits'.format(s)

    log('sample {}: astra classes'.format(s))
    cls, n_iter = astra_classes(s)
    log('sample {}: selecting {} in the disperse catalog'.format(s, label(s)))
    mag_all = h5_column(f_abs, 'R_MAG_ABS')
    idx = np.flatnonzero(np.asarray(mag_all) < cut)
    if len(idx) != len(cls):
        raise ValueError('sample {}: {} galaxies in disperse, {} in astra'.format(s, len(idx), len(cls)))

    ratio = h5_column(f_abs, 'd_nodes')[:100_000] / h5_column(f_norm, 'd_nodes')[:100_000]
    ell = float(np.median(ratio))
    if np.ptp(ratio) > 1e-6 * ell:
        raise ValueError('sample {}: d_abs / d_normalized is not constant'.format(s))

    out = np.empty(len(idx), dtype=CACHE_DTYPE)
    out['R_MAG_ABS'] = mag_all[idx]
    out['CLASS'] = cls
    del cls
    for name, (col, key, _, _, _) in DISTANCES.items():
        if key:
            log('sample {}: {} from the hdf5 (l = {:.4f} Mpc/h)'.format(s, key, ell))
            out[col] = h5_column(f_abs, key)[idx] / ell
    del idx

    log('sample {}: positions from {}'.format(s, sub.name))
    box = fitsio.read(str(sub), columns=['R_MAG_ABS', 'x', 'y', 'z'])
    if not np.array_equal(box['R_MAG_ABS'], out['R_MAG_ABS']):
        raise ValueError('sample {}: {} and the disperse catalog are not in the same order'.format(s, sub))
    crits = np.loadtxt(f_crits, comments='#', usecols=(0, 1, 2, 4))
    counts, mismatch = {}, {}
    n_check = min(N_CHECK, len(out))
    xyz_check = np.column_stack([box[c][:n_check] for c in 'xyz']).astype(np.float64)
    for name, (col, key, ctype, _, _) in DISTANCES.items():
        if ctype is None:
            continue
        tree = cKDTree(crits[crits[:, 3] == ctype, :3])
        counts[name] = tree.n
        if key:  # same convention as the hdf5 (euclidean distance to the .crits points)?
            d = tree.query(xyz_check, workers=-1)[0] / ell
            mismatch[name] = float(np.mean(np.abs(d - out[col][:n_check]) > 1e-3))
            log('sample {}: {} reproduced from {} .crits points of type {} for {:.3%} of {} galaxies'.format(
                s, key, tree.n, ctype, 1 - mismatch[name], n_check))
            if mismatch[name] > 0.01:
                raise ValueError('sample {}: the type-{} .crits points do not reproduce {}'.format(s, ctype, key))
        else:
            log('sample {}: distance to {} {}'.format(s, tree.n, name))
            for a in range(0, len(out), QUERY_CHUNK):
                b = min(a + QUERY_CHUNK, len(out))
                xyz = np.column_stack([box[c][a:b] for c in 'xyz']).astype(np.float64)
                out[col][a:b] = tree.query(xyz, workers=-1)[0] / ell
    del box

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npy')
    np.save(tmp, out)
    tmp.replace(path)
    meta = {'sample': s, 'cut': SAMPLES[s], 'n': len(out), 'ell': ell, 'n_iter': n_iter,
            'n_crits': counts, 'crits_check_mismatch': mismatch, 'crits': str(f_crits), 'hdf5': str(f_abs)}
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1) + '\n')
    log('sample {}: cached {} galaxies -> {}'.format(s, len(out), path))


def load(s, cache_dir, rebuild):
    path = cache_dir / 'sample_{}.npy'.format(s)
    if not rebuild and path.exists():
        data = np.load(path, mmap_mode='r')
        if data.dtype == CACHE_DTYPE:
            return data, json.loads(path.with_suffix('.json').read_text())
        log('sample {}: cache with old columns, rebuilding'.format(s))
    build_cache(s, path)
    return np.load(path, mmap_mode='r'), json.loads(path.with_suffix('.json').read_text())


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.png'), dpi=180)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)
    log('figure: {}'.format(path.with_suffix('.png')))


def panel_title(meta):
    return r'{} ($N = {}$, $\ell = {:.2f}\,h^{{-1}}$Mpc)'.format(
        label(meta['sample']), fmt_n(meta['n']), meta['ell'])


def class_legend(fig, npanels, all_style):
    """the four astra classes and All, with the same names and colors in every figure."""
    handles = [Line2D([0], [0], color=c, lw=1.8, label=l) for c, l in zip(COLORS, CLASSES)]
    handles.append(Line2D([0], [0], color=ALL_COLOR, lw=1.2, ls=all_style, label=ALL))
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles) if npanels > 1 else 3,
               fontsize=11)


def confusion(data, metas, out):
    samples = sorted(data)
    pairs = [(a, b) for i, a in enumerate(samples) for b in samples[i + 1:]]
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.2 * len(pairs), 5.8), constrained_layout=True,
                             squeeze=False)
    rows = []
    for ax, (a, b) in zip(axes[0], pairs):
        # sample b is contained in a, in the same order: its galaxies are those of a below cut b
        sel = data[a]['R_MAG_ABS'] < np.float32(SAMPLES[b])
        if sel.sum() != len(data[b]) or not np.array_equal(data[a]['R_MAG_ABS'][sel], data[b]['R_MAG_ABS']):
            raise ValueError('sample {} is not the subset of sample {} below {}'.format(b, a, SAMPLES[b]))
        m = np.bincount(4 * data[a]['CLASS'][sel].astype(np.int64) + data[b]['CLASS'],
                        minlength=16).reshape(4, 4)
        frac = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(frac, cmap='coolwarm', vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, '{:.1f}\\%\n{}'.format(100 * frac[i, j], fmt_n(m[i, j])), ha='center',
                        va='center', fontsize=10, color='black' if frac[i, j] > 0.2 else 'white')
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set_ylabel('Class in sample {} ({})'.format(a, label(a)))
        ax.set_xlabel('Class in sample {} ({})'.format(b, label(b)))
        ax.set_title(r'{} galaxies of sample {}, same class: {:.1f}\%'.format(
            fmt_n(m.sum()), b, 100 * np.trace(m) / m.sum()), fontsize=12)
        rows += [(a, b, CLASSES[i], *m[i]) for i in range(4)]
    fig.colorbar(im, ax=axes, shrink=0.7).set_label('Fraction within the row class')
    fig.suptitle('ASTRA class of the same galaxies in two samples', fontsize=14)
    save(fig, out / 'cubic_disperse_confusion_samples')
    np.savetxt(out / 'cubic_disperse_confusion_samples.csv', np.array(rows, dtype=object), fmt='%s',
               delimiter=',', header='sample_rows,sample_cols,row_class,' + ','.join(CLASSES), comments='')


def log_edges(data, col, nbins):
    allv = np.concatenate([np.asarray(d[col][::50]) for d in data.values()])
    lo, hi = np.percentile(allv[allv > 0], [0.1, 99.9])
    return np.logspace(np.log10(lo), np.log10(hi), nbins + 1)


def fractions(data, metas, name, out, nbins, min_count):
    col, _, _, xlabel, title = DISTANCES[name]
    edges = log_edges(data, col, nbins)
    centers = np.sqrt(edges[:-1] * edges[1:])
    samples = sorted(data)
    fig, axes = plt.subplots(1, len(samples), figsize=(5 * len(samples), 4.8), sharey=True,
                             constrained_layout=True, squeeze=False)
    rows = []
    for ax, s in zip(axes[0], samples):
        d, cls = data[s][col], data[s]['CLASS']
        b = np.digitize(d, edges) - 1
        ok = (b >= 0) & (b < nbins)
        counts = np.bincount(4 * b[ok] + cls[ok], minlength=4 * nbins).reshape(nbins, 4)
        n = counts.sum(axis=1)
        good = n >= min_count
        overall = np.bincount(cls, minlength=4) / len(cls)
        for k in range(4):
            f = counts[:, k] / np.maximum(n, 1)
            ax.plot(centers[good], f[good], color=COLORS[k], lw=1.8, marker='o', ms=2.5)
            ax.axhline(overall[k], color=COLORS[k], lw=1, ls=':')  # fraction of the class in All
        ax.set_xscale('log')
        ax.set_ylim(0, 1)
        ax.set_xlabel(xlabel)
        ax.set_title(panel_title(metas[s]), fontsize=11)
        ax.grid(alpha=0.2)
        rows += [(s, edges[i], edges[i + 1], n[i], *counts[i]) for i in range(nbins)]
    axes[0, 0].set_ylabel('Fraction of galaxies in each ASTRA class')
    class_legend(fig, len(samples), ':')
    fig.suptitle('ASTRA classes vs distance to the {}'.format(title), fontsize=13)
    save(fig, out / 'cubic_disperse_fraction_d_{}'.format(name))
    np.savetxt(out / 'cubic_disperse_fraction_d_{}.csv'.format(name), np.array(rows), delimiter=',',
               fmt=['%d', '%.6g', '%.6g', '%d', '%d', '%d', '%d', '%d'], comments='',
               header='sample,d_lo,d_hi,n,' + ','.join(c.lower() for c in CLASSES))


def cdfs(data, metas, name, out, npoints=400):
    col, _, _, xlabel, title = DISTANCES[name]
    grid = log_edges(data, col, npoints - 1)
    samples = sorted(data)
    fig, axes = plt.subplots(1, len(samples), figsize=(5 * len(samples), 4.8), sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, s in zip(axes[0], samples):
        d, cls = np.asarray(data[s][col]), np.asarray(data[s]['CLASS'])
        lines = []
        for k in list(range(4)) + [None]:  # the four classes, then All
            v = np.sort(d if k is None else d[cls == k])
            if not len(v):
                continue
            if k is None:
                ax.plot(grid, np.searchsorted(v, grid, side='right') / len(v), lw=1.2, color=ALL_COLOR, ls='--')
            else:
                ax.plot(grid, np.searchsorted(v, grid, side='right') / len(v), lw=1.8, color=COLORS[k])
            lines.append('{}: {:.2f}'.format(ALL if k is None else CLASSES[k], v[len(v) // 2]))
        ax.text(0.04, 0.96, 'Median\n' + '\n'.join(lines), transform=ax.transAxes, ha='left', va='top',
                fontsize=9, bbox=BOX)
        ax.set_xscale('log')
        ax.set_ylim(0, 1)
        ax.set_xlabel(xlabel)
        ax.set_title(panel_title(metas[s]), fontsize=11)
        ax.grid(alpha=0.2)
        log('sample {} {}: median d/l {}'.format(s, name, ' | '.join(lines)))
    axes[0, 0].set_ylabel('Cumulative fraction')
    class_legend(fig, len(samples), '--')
    fig.suptitle('Distance to the {} for each ASTRA class'.format(title), fontsize=13)
    save(fig, out / 'cubic_disperse_cdf_d_{}'.format(name))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--samples', type=int, nargs='+', choices=sorted(SAMPLES), default=sorted(SAMPLES))
    p.add_argument('--cache-dir', type=Path, default=RUNS / 'disperse_compare_cache')
    p.add_argument('--rebuild-cache', action='store_true', help='recompute the per-galaxy columns')
    p.add_argument('--output-dir', type=Path, default=HERE)
    p.add_argument('--bins', type=int, default=30, help='log bins of d / l in the fraction plots')
    p.add_argument('--min-count', type=int, default=1000, help='hide fraction bins with fewer galaxies')
    args = p.parse_args()

    data, metas = {}, {}
    for s in args.samples:
        data[s], metas[s] = load(s, args.cache_dir, args.rebuild_cache)
        log('sample {}: {} galaxies, l = {:.3f} Mpc/h, {} astra iterations, .crits points {}'.format(
            s, metas[s]['n'], metas[s]['ell'], metas[s]['n_iter'], metas[s]['n_crits']))
    confusion(data, metas, args.output_dir)
    for name in DISTANCES:
        fractions(data, metas, name, args.output_dir, args.bins, args.min_count)
        cdfs(data, metas, name, args.output_dir)


if __name__ == '__main__':
    main()
