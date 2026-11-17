import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
matplotlib.rcParams['text.usetex'] = True

from cubic_astra_vs_disperse import DISPERSE, RUNS, SAMPLES, astra_classes, fmt_n, label, log, tag
from cubic_environment_fractions import CLASSES, COLORS, HERE

BOX_SIZE = 2000.0
FILAMENT = CLASSES.index('Filament')
OTHERS = ', '.join(c for c in CLASSES if c != 'Filament')
UNIT = r'$h^{-1}$Mpc'


def segments(s, cache_dir):
    """(n, 6) float32 arc segments U0 U1 U2 V0 V1 V2 of the disperse skeleton of sample s."""
    path = cache_dir / 'segs_{}.npy'.format(s)
    if not path.exists():
        src = DISPERSE / 'BGS_box_ph000_2000Mpc_mag_{}.txt.NDnet_s4.up.NDskl.a.segs'.format(tag(s))
        log('sample {}: parsing {}'.format(s, src.name))
        seg = pd.read_csv(src, comment='#', sep=' ', header=None, usecols=range(6), dtype=np.float32,
                          engine='c').to_numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp.npy')
        np.save(tmp, seg)
        tmp.replace(path)
        log('sample {}: cached {} segments -> {}'.format(s, len(seg), path))
    return np.load(path, mmap_mode='r')


def slab_segments(seg, lo, hi):
    """xy projection of the part of each segment inside the slab lo[2] <= z < hi[2], for the
    segments that overlap the xy window. returns (n, 2, 2) for a LineCollection."""
    zu, zv = np.asarray(seg[:, 2]), np.asarray(seg[:, 5])
    keep = np.flatnonzero((np.minimum(zu, zv) < hi[2]) & (np.maximum(zu, zv) >= lo[2]))
    u = np.asarray(seg[keep, :3], dtype=np.float64)
    v = np.asarray(seg[keep, 3:], dtype=np.float64)
    dz = v[:, 2] - u[:, 2]
    flat = dz == 0  # inside the slab already (kept above)
    with np.errstate(divide='ignore', invalid='ignore'):
        t0 = np.where(flat, 0.0, (lo[2] - u[:, 2]) / dz)
        t1 = np.where(flat, 1.0, (hi[2] - u[:, 2]) / dz)
    ta = np.clip(np.minimum(t0, t1), 0, 1)[:, None]
    tb = np.clip(np.maximum(t0, t1), 0, 1)[:, None]
    a = (u + ta * (v - u))[:, :2]
    b = (u + tb * (v - u))[:, :2]
    inside = np.all(np.maximum(a, b) >= lo[:2], axis=1) & np.all(np.minimum(a, b) < hi[:2], axis=1)
    return np.stack([a[inside], b[inside]], axis=1)


def slab_galaxies(s, lo, hi, iteration, chunk):
    """x, y and astra class of the galaxies of sample s inside the box lo <= xyz < hi."""
    cls, n_iter = astra_classes(s)
    points = np.load(RUNS / 'BGS_box_ph000_{}'.format(s) / 'points' / 'iter_{:03d}.npy'.format(iteration),
                     mmap_mode='r')
    xs, ys, cs = [], [], []
    for a in range(0, len(cls), chunk):
        b = min(a + chunk, len(cls))
        blk = np.asarray(points[a:b][['TARGETID', 'XCART', 'YCART', 'ZCART']])
        if not np.array_equal(blk['TARGETID'], np.arange(a + 1, b + 1)):
            raise ValueError('sample {}: real TARGETIDs are not row + 1 at row {}'.format(s, a))
        m = np.ones(b - a, dtype=bool)
        for k, f in enumerate(('XCART', 'YCART', 'ZCART')):
            m &= (blk[f] >= lo[k]) & (blk[f] < hi[k])
        xs.append(blk['XCART'][m])
        ys.append(blk['YCART'][m])
        cs.append(cls[a:b][m])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(cs), len(cls), n_iter


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--samples', type=int, nargs='+', choices=sorted(SAMPLES), default=sorted(SAMPLES))
    p.add_argument('--z0', type=float, default=1000.0, help='center of the z slab')
    p.add_argument('--dz', type=float, default=10.0, help='slab thickness')
    p.add_argument('--xy-range', type=float, nargs=2, default=(800.0, 1200.0), metavar=('LO', 'HI'))
    p.add_argument('--iteration', type=int, default=0, help='astra iteration with the saved positions')
    p.add_argument('--point-size', type=float, default=1.5,
                   help='marker size for the densest sample; others scale with their l')
    p.add_argument('--line-width', type=float, default=0.7)
    p.add_argument('--no-others', dest='others', action='store_false',
                   help='do not draw the galaxies of the other astra classes')
    p.add_argument('--cache-dir', type=Path, default=RUNS / 'disperse_compare_cache')
    p.add_argument('--chunk', type=int, default=8_000_000)
    p.add_argument('--output', type=Path, default=None)
    args = p.parse_args()

    lo = np.array([args.xy_range[0], args.xy_range[0], args.z0 - args.dz / 2])
    hi = np.array([args.xy_range[1], args.xy_range[1], args.z0 + args.dz / 2])
    samples = sorted(args.samples)  # densest first: its l sets the reference marker size
    # fixed margins: constrained_layout misplaces the titles and legend with equal-aspect panels
    fig, axes = plt.subplots(1, len(samples), figsize=(5 * len(samples) + 0.6, 6.4), sharex=True, sharey=True,
                             squeeze=False)
    single = len(samples) == 1  # narrow figure: legend in one column, title in two lines
    fig.subplots_adjust(left=0.6 / (5 * len(samples) + 0.6), right=0.99, top=0.8 if single else 0.84,
                        bottom=0.27 if single else 0.17, wspace=0.06)
    ell_min = None
    for ax, s in zip(axes[0], samples):
        x, y, cls, n_all, n_iter = slab_galaxies(s, lo, hi, args.iteration, args.chunk)
        lines = slab_segments(segments(s, args.cache_dir), lo, hi)
        ell = (BOX_SIZE ** 3 / n_all) ** (1 / 3)
        ell_min = ell if ell_min is None else ell_min
        size = args.point_size * ell / ell_min
        fil = cls == FILAMENT
        log('sample {}: {} galaxies in the slab ({} Filament), {} spine segments'.format(
            s, len(x), fil.sum(), len(lines)))
        if args.others:
            ax.scatter(x[~fil], y[~fil], s=size, c='0.75', linewidths=0, rasterized=True)
        ax.scatter(x[fil], y[fil], s=size, c=COLORS[FILAMENT], linewidths=0, rasterized=True)
        ax.add_collection(LineCollection(lines, colors='black', linewidths=args.line_width))
        ax.set_title(r'{} ($\ell = {:.2f}\,${})'.format(label(s), ell, UNIT) + '\n'
                     + r'{} galaxies, {} Filament'.format(fmt_n(len(x)), fmt_n(fil.sum())), fontsize=11)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect('equal')
        ax.set_xlabel(r'$x$ [{}]'.format(UNIT))
    axes[0, 0].set_ylabel(r'$y$ [{}]'.format(UNIT))
    handles = [Line2D([0], [0], ls='', marker='o', ms=5, color=COLORS[FILAMENT], label='ASTRA Filament')]
    if args.others:
        handles.append(Line2D([0], [0], ls='', marker='o', ms=5, color='0.75', label='ASTRA ' + OTHERS))
    handles.append(Line2D([0], [0], color='black', lw=1.2, label='DisPerSE filament spine'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=1 if single else len(handles),
               fontsize=11)
    fig.suptitle(r'$z \in [{:g}, {:g})\,${},{}ASTRA class: max probability over {} iterations'.format(
        lo[2], hi[2], UNIT, '\n' if single else ' ', n_iter), fontsize=13, y=0.985)

    out = args.output or HERE / 'cubic_slice_disperse_z{:g}_dz{:g}_xy{:g}-{:g}'.format(
        args.z0, args.dz, lo[0], hi[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.png'), dpi=200)
    fig.savefig(out.with_suffix('.pdf'), dpi=200)
    plt.close(fig)
    log('figure: {}'.format(out.with_suffix('.png')))


if __name__ == '__main__':
    main()
