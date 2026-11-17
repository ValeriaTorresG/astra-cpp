"""
count, mass (centrals, satellites) and volume fraction of each webtype class in the cubic box.

four stacked bars:
  count fraction:  real galaxies per argmax class of probability/all_completed.npy
                   (PVOID, PSHEET, PFILAMENT, PKNOT; ties go to the first class in the
                   order void < sheet < filament < knot, their number is reported)
  mass fraction:   HALO_MASS summed per argmax class, separately for centrals (cen == 1,
                   one per halo) and satellites (cen == 0, each carries its host halo mass,
                   so a halo is weighted by its number of satellites)
  volume fraction: uniform randoms per class, from stats.webtype_random of each completed
                   iteration summary (randoms change between iterations, so no argmax:
                   mean over iterations, std in the csv)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['text.usetex'] = True
from matplotlib.patches import Patch

ROOT = Path('/pscratch/sd/v/vtorresg/astra-cpp-runs/cubic/BGS_box_ph000')
HERE = Path(__file__).resolve().parent
FIELDS = ('PVOID', 'PSHEET', 'PFILAMENT', 'PKNOT')
KEYS = ('void', 'sheet', 'filament', 'knot')
CLASSES = ('Void', 'Sheet', 'Filament', 'Knot')
COLORS = ('#28A6A6', '#3B5BA9', '#EEA23A', '#CB4055')  # as plots/cutsky/cutsky_ra_distance_wedge_classified.py
CHUNK = 4_000_000


def completed_summaries(root):
    out = {}
    for path in sorted((root / 'summary').glob('iter_*.json')):
        s = json.loads(path.read_text())
        if s.get('status') == 'complete':
            out[int(path.stem.split('_')[1])] = s
    return out


def volume_fractions(summaries):
    """mean and std over iterations of the random fraction per class."""
    per_it = []
    for it, s in summaries.items():
        c = np.array([s['stats']['webtype_random'][k] for k in KEYS], dtype=np.float64)
        per_it.append(c / c.sum())
    per_it = np.array(per_it)
    return per_it.mean(axis=0), per_it.std(axis=0)


def galaxy_classes(block, start, end, from_probability):
    """class of each real galaxy in a block, and the number of tied maxima (argmax only)."""
    if not np.array_equal(block['TARGETID'], np.arange(start + 1, end + 1)):
        raise ValueError('real TARGETIDs are not file row + 1 at row {}'.format(start))
    if not from_probability:
        if not block['ISDATA'].all():
            raise ValueError('rows {}-{} of the classification are not all real galaxies'.format(start, end))
        return block['WEBTYPE'].astype(np.intp), 0
    p = np.column_stack([block[f] for f in FIELDS])
    ties = int(np.count_nonzero((p == p.max(axis=1, keepdims=True)).sum(axis=1) > 1))
    return p.argmax(axis=1), ties


def class_sums(source, n_real, from_probability, box_file, stride=1):
    """galaxy counts and summed halo mass (centrals, all) per class, plus argmax ties.

    source: probability/all_completed.npy (argmax) or classification/iter_XXX.npy (WEBTYPE
    of the first n_real rows, the real galaxies).
    """
    import fitsio
    table = np.load(source, mmap_mode='r')
    count = np.zeros(4, dtype=np.int64)
    mass_cen = np.zeros(4)
    mass_all = np.zeros(4)
    ties = 0
    with fitsio.FITS(str(box_file)) as fits:
        hdu = fits[1]
        if hdu.get_nrows() != n_real:
            raise ValueError('box file has {:,} rows, run has n_real = {:,}'.format(hdu.get_nrows(), n_real))
        n = n_real
        for start in range(0, n, CHUNK * stride):  # the box lists centrals first, then satellites
            end = min(start + CHUNK, n)
            best, t = galaxy_classes(np.asarray(table[start:end]), start, end, from_probability)
            ties += t
            box = hdu['HALO_MASS', 'cen'][start:end]
            mass = box['HALO_MASS'].astype(np.float64)
            cen = box['cen'] == 1
            count += np.bincount(best, minlength=4)
            mass_all += np.bincount(best, weights=mass, minlength=4)
            mass_cen += np.bincount(best[cen], weights=mass[cen], minlength=4)
            print('  {:>12,} / {:,}'.format(end, n), end='\r', flush=True)
    print()
    return {'count': count, 'mass_cen': mass_cen, 'mass_all': mass_all, 'ties': ties}


def cached_sums(source, n_real, from_probability, box_file, stride, cache_dir, recompute):
    stamp = [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in (source, box_file)]
    key = hashlib.sha256(json.dumps([stamp, n_real, stride, CHUNK]).encode()).hexdigest()[:16]
    cache = cache_dir / '{}_sums_{}.npz'.format('argmax' if from_probability else source.stem, key)
    if cache.exists() and not recompute:
        with np.load(cache) as saved:
            return {k: saved[k] for k in saved.files}
    sums = class_sums(source, n_real, from_probability, box_file, stride)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name('{}.tmp.{}.npz'.format(cache.stem, os.getpid()))
    np.savez(tmp, **sums)
    os.replace(tmp, cache)
    return sums


TEXT_COLORS = ('white', 'white', 'black', 'white')  # dark text on the light filament orange


def percent(frac):
    if 0 < frac < 0.0005:
        return r'\textsf{$<$0.1\%}'
    return r'\textsf{{{:.1f}\%}}'.format(100 * frac)  # latex sans, as in the other astra figures


SLOTS = 4  # bar positions in the figure: fewer bars keep the same size and are centred


def plot(path, bars, title, small=0.04, gap=0.035):
    """bars: list of (label, fractions). numbers in latex, labels and legend without.

    segments thinner than `small` get their label outside: above the bar for the top
    segment, otherwise to the right, pushed apart by at least `gap` with a leader line.
    """
    fig, ax = plt.subplots(figsize=(7.6, 6.0), constrained_layout=True)
    width = 0.6
    xs = (SLOTS - len(bars)) / 2 + np.arange(len(bars))
    for x, (label, fractions) in zip(xs, bars):
        bottom = 0.0
        outside = []  # (segment centre, text) of thin inner segments
        for k, frac in enumerate(fractions):
            ax.bar(x, frac, bottom=bottom, width=width, color=COLORS[k], edgecolor='white', lw=1.0, zorder=2)
            if frac >= small:
                ax.text(x, bottom + frac / 2, percent(frac), ha='center', va='center', color=TEXT_COLORS[k],
                        fontsize=11, zorder=3)
            elif k == len(fractions) - 1:  # thin top segment: label above the bar
                ax.text(x, bottom + frac + 0.006, percent(frac), ha='center', va='bottom', color='black',
                        fontsize=11, zorder=3)
            else:
                outside.append((bottom + frac / 2, percent(frac)))
            bottom += frac
        y_text = -np.inf
        for y, text in outside:
            y_text = max(y + 0.012, y_text + gap)  # start slightly above 0 so the label clears the axis
            ax.annotate(text, xy=(x + width / 2, y), xytext=(x + width / 2 + 0.08, y_text), ha='left',
                        va='center', fontsize=10, color='black', zorder=3,
                        arrowprops=dict(arrowstyle='-', color='0.4', lw=0.6, shrinkA=0, shrinkB=1))
    ax.set_xlim(-0.55, SLOTS - 0.45)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(xs)
    ax.set_xticklabels([label for label, _ in bars], fontsize=11)
    ax.tick_params(axis='x', length=0)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel('Fraction')
    ax.grid(axis='y', alpha=0.2, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=12)
    handles = [Patch(facecolor=c, edgecolor='none', label=l) for c, l in zip(COLORS, CLASSES)]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=4,
              frameon=False, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)
    print('figure: {} (+ .pdf)'.format(path))


def randoms_figure(args, summaries):
    """count fraction of the uniform randoms of one iteration (= its volume fraction).

    the counts are stats.webtype_random of the run summary: the WEBTYPE of the random rows
    of classification/iter_XXX.npy, counted by the run itself.
    """
    iteration = 0 if args.iteration is None else args.iteration
    if iteration not in summaries:
        raise SystemExit('iteration {} is not complete in {}'.format(iteration, args.root))
    s = summaries[iteration]
    counts = np.array([s['stats']['webtype_random'][k] for k in KEYS], dtype=np.int64)
    if counts.sum() != int(s['n_random']):
        raise SystemExit('webtype_random adds up to {:,}, n_random = {:,}'.format(counts.sum(), s['n_random']))
    fractions = counts / counts.sum()
    output = args.output or HERE / 'cubic_environment_fractions_randoms_iter{:03d}.png'.format(iteration)

    csv = output.with_suffix('.csv')
    with open(csv, 'w') as fh:
        fh.write('class,n_randoms,count_fraction\n')
        for name, c, f in zip(CLASSES, counts, fractions):
            fh.write('{},{},{:.8f}\n'.format(name, int(c), f))
    print('csv: {}'.format(csv))
    print('iteration {}: N = {:,} randoms'.format(iteration, int(counts.sum())))
    for name, c, f in zip(CLASSES, counts, fractions):
        print('  {:9s} {:>12,}  {:6.2f}%'.format(name, int(c), 100 * f))
    title = 'ASTRA environment of the randoms, cubic box, iteration {}'.format(iteration)
    plot(output, [('Count fraction', fractions)], title)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--iteration', type=int, default=None,
                   help='use this iteration only: galaxy WEBTYPE and its randoms (default: argmax over all)')
    p.add_argument('--randoms', action='store_true',
                   help='only the count fraction of the randoms of --iteration (default 0), centred')
    p.add_argument('--chunk-stride', type=int, default=1,
                   help='use every k-th block of {:,} galaxies (testing; default: all)'.format(CHUNK))
    p.add_argument('--cache-dir', type=Path, default=HERE / 'cubic_environment_fractions_cache')
    p.add_argument('--recompute', action='store_true')
    p.add_argument('--output', type=Path, default=None,
                   help='default: cubic_environment_fractions[_randoms][_iterXXX].png next to this script')
    args = p.parse_args()

    summaries = completed_summaries(args.root)
    if not summaries:
        raise SystemExit('no completed iterations in {}'.format(args.root))
    if args.randoms:
        randoms_figure(args, summaries)
        return
    if args.iteration is not None:
        if args.iteration not in summaries:
            raise SystemExit('iteration {} is not complete in {}'.format(args.iteration, args.root))
        summaries = {args.iteration: summaries[args.iteration]}
    first = next(iter(summaries.values()))
    if first.get('catalog') != 'cubic' or first['config'].get('subbox'):
        raise SystemExit('not a full cubic run: TARGETID is not box file row + 1')
    n_real = int(first['n_real'])
    if args.iteration is None:
        source = args.root / 'probability' / 'all_completed.npy'
        tag, title = '', 'ASTRA environment (max probability), cubic box, {} iterations'.format(len(summaries))
    else:
        source = args.root / 'classification' / 'iter_{:03d}.npy'.format(args.iteration)
        tag, title = '_iter{:03d}'.format(args.iteration), 'ASTRA environment, cubic box, iteration {}'.format(
            args.iteration)
    if not source.exists():
        raise SystemExit('missing {}'.format(source))
    output = args.output or HERE / 'cubic_environment_fractions{}.png'.format(tag)

    sums = cached_sums(source, n_real, args.iteration is None, Path(first['config']['box_file']),
                       args.chunk_stride, args.cache_dir, args.recompute)
    if args.iteration is not None and args.chunk_stride == 1:  # cross-check with the run summary
        expected = [first['stats']['webtype_data'][k] for k in KEYS]
        if list(map(int, sums['count'])) != expected:
            raise SystemExit('class counts {} differ from the summary {}'.format(sums['count'], expected))
    count = sums['count'] / sums['count'].sum()
    mass_sat = sums['mass_all'] - sums['mass_cen']
    mass_cen = sums['mass_cen'] / sums['mass_cen'].sum()
    mass_sat = mass_sat / mass_sat.sum()
    volume, volume_std = volume_fractions(summaries)

    csv = output.with_suffix('.csv')
    with open(csv, 'w') as fh:
        fh.write('class,n_galaxies,count_fraction,mass_fraction_centrals,mass_fraction_satellites,'
                 'volume_fraction,volume_fraction_std\n')
        for k, name in enumerate(CLASSES):
            fh.write('{},{},{:.8f},{:.8f},{:.8f},{:.8f},{:.2e}\n'.format(
                name, int(sums['count'][k]), count[k], mass_cen[k], mass_sat[k], volume[k], volume_std[k]))
    print('csv: {}'.format(csv))
    total = int(sums['count'].sum())
    ties = '' if args.iteration is not None else ' | tied maximum: {:,} ({:.3f}%)'.format(
        int(sums['ties']), 100 * int(sums['ties']) / total)
    print('N = {:,} galaxies{} | volume from {} iteration(s)'.format(total, ties, len(summaries)))
    print('  {:9s} {:>8s} {:>9s} {:>9s} {:>8s}'.format('', 'count', 'mass cen', 'mass sat', 'volume'))
    for k, name in enumerate(CLASSES):
        print('  {:9s} {:7.2f}% {:8.2f}% {:8.2f}% {:7.2f}%'.format(
            name, 100 * count[k], 100 * mass_cen[k], 100 * mass_sat[k], 100 * volume[k]))
    plot(output, [('Count fraction', count), ('Mass fraction\n(centrals)', mass_cen),
                       ('Mass fraction\n(satellites)', mass_sat), ('Volume fraction', volume)], title)


if __name__ == '__main__':
    main()
