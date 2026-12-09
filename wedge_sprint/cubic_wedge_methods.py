import argparse, sys, time
from pathlib import Path

import fitsio
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'kp_data'))

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.transforms import offset_copy

from cubic_astra_vs_disperse import RUNS, SAMPLES, astra_classes
from cubic_environment_fractions import completed_summaries
from cubic_slice_disperse import segments

CACHE = Path('/pscratch/sd/v/vtorresg/astra-cpp-cache/wedge_sprint/cubic_wedge_methods_cache')
VOIDFINDER = Path('/pscratch/sd/h/hrincon/forJaime/Abacus_box_VoidFinder_Output.fits')
BOX = 2000.0

CLASS_NAMES = ('Void', 'Sheet', 'Filament', 'Knot')
CLASS_COLORS = ('#BFE3E0', '#93A9D6', '#E8891C', '#B2182B')
SPINE_COLOR = '#5C3317'
ASTRA_FIL_COLOR = SPINE_COLOR
R_NORM = Normalize(vmin=-1.0, vmax=1.0)
VOID_FACE, VOID_EDGE = '#DCE8E8', '#3F7B74'
GRAY_LIGHT = '#8A8A8A'
SEPARATOR_OVERSHOOT_PT = 16.0
TEXT = '#111111'
UNIT = r'h^{-1}\,\mathrm{Mpc}'
METHOD_LABELS = {'astra': 'Classification', 'disperse': 'Filamentary', 'voids': 'Voids'}
METHOD_NAMES = {'astra': 'ASTRA', 'disperse': 'DisPerSE', 'voids': 'VoidFinder'}

plt.style.use('default')
plt.rcParams.update({'text.usetex': True, 
                     #'font.family': 'serif', 'savefig.facecolor': 'white'
                     })


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sample', type=int, choices=sorted(SAMPLES), default=2,
                   help='magnitude cut of astra and DisPerSE: 1 M_r<-19.3, 2 M_r<-20.1, 3 M_r<-21.35')
    p.add_argument('--order', nargs=3, choices=list(METHOD_LABELS), default=['astra', 'disperse', 'voids'],
                   help='methods of the sectors, left to right')
    p.add_argument('--observer', type=float, nargs=3, default=[1000.0, 1000.0, 1000.0], metavar=('X', 'Y', 'Z'))
    p.add_argument('--dec0', type=float, default=0.0, help='slice center [deg]')
    p.add_argument('--dec-width', type=float, default=10.0, help='slice width [deg]')
    p.add_argument('--ra-range', type=float, nargs=2, default=[0.0, 120.0], metavar=('MIN', 'MAX'))
    p.add_argument('--rmin', type=float, default=0.0, help='inner radius [h^-1 Mpc]')
    p.add_argument('--rmax', type=float, default=500.0, help='outer radius [h^-1 Mpc]')
    p.add_argument('--r-tick-step', type=float, default=200.0)
    p.add_argument('--point-size', type=float, default=1.0, help='marker size of the galaxies in every sector')
    p.add_argument('--astra-color', choices=['class', 'r'], default='class',
                   help='astra galaxies colored by their class (argmax of the probabilities) or by r')
    p.add_argument('--r-iteration', default='0', help="astra iteration whose r colors the galaxies, or 'mean'")
    p.add_argument('--cmap', default='RdBu_r', help='colormap of r')
    p.add_argument('--gray-size', type=float, default=None, help='gray galaxies (default: 0.6 x --point-size)')
    p.add_argument('--voidfinder-size', type=float, default=None,
                   help='gray VoidFinder galaxies (default: 0.6 x --point-size)')
    p.add_argument('--method-names', action='store_true',
                   help='ASTRA / DisPerSE / VoidFinder outside the wedge, beside the edges and below the apex')
    p.add_argument('--ticks', action=argparse.BooleanOptionalAction, default=True,
                   help='discreet RA ticks at the sector edges and d ticks on the right edge')
    p.add_argument('--void-slab', type=float, default=15.0,
                   help='void sector: VoidFinder galaxies within this thickness [h^-1 Mpc] around the central '
                        'cone, where the sections are cut (0: the whole slice)')
    p.add_argument('--void-galaxies', choices=['sample', 'voidfinder'], default='sample',
                   help='gray points of the void sector: the sample of the other sectors in the same slice '
                        '(continuous wedge), or the VoidFinder input galaxies in a thin slab (--void-slab)')
    # astra filaments
    p.add_argument('--astra-filaments', action='store_true', help='draw the astra filaments (MST) over the r points')
    p.add_argument('--r-link', type=float, default=None,
                   help='astra filament linking length [h^-1 Mpc] (default: 0.9 x the mean separation of the sample)')
    p.add_argument('--min-galaxies', type=int, default=10)
    p.add_argument('--astra-fil-lw', type=float, default=0.45)
    p.add_argument('--spine-lw', type=float, default=0.55)
    # voids
    p.add_argument('--void-mode', choices=['section', 'projected'], default='section')
    p.add_argument('--void-max-edge', type=int, default=2, help='keep voids with edge flag <= this (0: interior)')
    p.add_argument('--min-void-radius', type=float, default=5.0, help='drawn radius >= this [h^-1 Mpc]')
    p.add_argument('--void-alpha', type=float, default=0.75,
                   help='opacity of the light void interior over the gray galaxies')
    p.add_argument('--wedge-width', type=float, default=10.0, help='width of the wedge in the figure [in]')
    p.add_argument('--dpi', type=int, default=400)
    p.add_argument('--cache-dir', type=Path, default=CACHE)
    p.add_argument('--rebuild-cache', action='store_true')
    p.add_argument('--outdir', type=Path, default=HERE)
    args = p.parse_args()
    if len(set(args.order)) != 3:
        p.error('--order needs the three methods once each')
    args.gray_size = 0.6 * args.point_size if args.gray_size is None else args.gray_size
    args.voidfinder_size = 0.6 * args.point_size if args.voidfinder_size is None else args.voidfinder_size
    if not args.ra_range[0] < args.ra_range[1] <= args.ra_range[0] + 360:
        p.error('--ra-range must be increasing and span at most 360 deg')
    if args.r_iteration != 'mean' and not args.r_iteration.isdigit():
        p.error("--r-iteration must be an integer or 'mean'")
    if args.r_link is None:     # 0.9 l: 10 h^-1 Mpc for M_r < -21.35, 5 for M_r < -20.1
        n_gal = len(np.load(RUNS / f'BGS_box_ph000_{args.sample}' / 'probability' / 'all_completed.npy', mmap_mode='r'))
        args.r_link = round(0.9 * (BOX ** 3 / n_gal) ** (1 / 3), 1)
    face = min(min(o, BOX - o) for o in args.observer)
    return args


# --------------------------------------------------------------------------------------- coords
def sky(args, xyz):
    """d [h^-1 Mpc], RA in [ra_min, ra_min + 360) and DEC [deg] seen from the observer."""
    v = np.asarray(xyz, dtype=np.float64) - np.asarray(args.observer)
    d = np.linalg.norm(v, axis=1)
    ra = (np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) - args.ra_range[0]) % 360.0 + args.ra_range[0]
    dec = np.rad2deg(np.arcsin(np.clip(v[:, 2] / np.where(d > 0, d, 1.0), -1.0, 1.0)))
    return d, ra, dec


def in_slice(args, d, ra, dec, pad=0.0):
    pad_deg = np.rad2deg(pad / np.maximum(d, max(pad, 1.0))) if pad else 0.0
    return ((np.abs(dec - args.dec0) <= 0.5 * args.dec_width + pad_deg) & (d >= args.rmin - pad)
            & (d <= args.rmax + pad) & (ra >= args.ra_range[0] - pad_deg) & (ra <= args.ra_range[1] + pad_deg))


def slice_tag(args):
    o = '-'.join(f'{x:g}' for x in args.observer)
    return (f'obs{o}_dec{args.dec0:g}_w{args.dec_width:g}_ra{args.ra_range[0]:g}-{args.ra_range[1]:g}'
            f'_r{args.rmin:g}-{args.rmax:g}').replace('.', 'p')


# --------------------------------------------------------------------------------------------- data
def sample_galaxies(args, pad=30.0):
    path = args.cache_dir / f'sample{args.sample}_v2_{slice_tag(args)}_pad{pad:g}.npy'
    if path.exists() and not args.rebuild_cache:
        return np.load(path)
    log(f'sample {args.sample}: astra classes and positions (run BGS_box_ph000_{args.sample})')
    cls, n_iter = astra_classes(args.sample)
    pts = np.load(RUNS / f'BGS_box_ph000_{args.sample}' / 'points' / 'iter_000.npy', mmap_mode='r')
    head = pts[:len(cls)]
    if not np.array_equal(head['TARGETID'], np.arange(1, len(cls) + 1)):
        raise ValueError('the real rows of points/iter_000.npy are not TARGETID = row + 1')
    xyz = np.column_stack([head[c] for c in ('XCART', 'YCART', 'ZCART')]).astype(np.float64)
    d, ra, dec = sky(args, xyz)
    near = in_slice(args, d, ra, dec, pad=pad)
    out = np.zeros(int(near.sum()), dtype=[('ROW', 'i8'), ('D', 'f4'), ('RA', 'f4'), ('DEC', 'f4'), ('CLASS', 'u1'),
                                           ('XYZ', 'f4', 3), ('IN', '?')])
    out['ROW'] = np.flatnonzero(near)
    out['D'], out['RA'], out['DEC'], out['CLASS'], out['XYZ'] = d[near], ra[near], dec[near], cls[near], xyz[near]
    out['IN'] = in_slice(args, d[near], ra[near], dec[near])
    log(f'sample {args.sample}: {int(out["IN"].sum()):,} of {len(cls):,} galaxies in the slice '
        f'({len(out):,} within {pad:g} h^-1 Mpc, {n_iter} astra iterations)')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def astra_r(args, rows):
    root = RUNS / f'BGS_box_ph000_{args.sample}'
    summaries = completed_summaries(root)
    iters = sorted(summaries) if args.r_iteration == 'mean' else [int(args.r_iteration)]
    if not iters or any(i not in summaries for i in iters):
        raise ValueError(f'{root}: iteration(s) {args.r_iteration} not complete')
    order = np.argsort(rows)
    srows = rows[order]
    r = np.zeros(len(rows))
    for i in iters:
        c = np.load(root / 'classification' / f'iter_{i:03d}.npy', mmap_mode='r')
        if not np.array_equal(c['TARGETID'][srows[[0, -1]]], srows[[0, -1]] + 1):
            raise ValueError(f'{root}/classification/iter_{i:03d}.npy: TARGETID is not row + 1')
        r[order] += c['R'][srows]
    cfg = summaries[iters[0]].get('config', {})
    thresholds = [cfg.get(k, d) for k, d in (('r_lower', -0.25), ('r_med', 0.25), ('r_upper', 0.65))]
    return r / len(iters), thresholds


def astra_filaments(args, gal):
    """#! MST edges (index pairs into gal) of the astra Filament galaxies near the slice (doesnt look that good)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    from scipy.spatial import cKDTree
    fil = np.flatnonzero(gal['CLASS'] == 2)
    xyz = gal['XYZ'][fil].astype(np.float64)
    n = len(fil)
    pairs = cKDTree(xyz).query_pairs(args.r_link, output_type='ndarray')
    length = np.maximum(np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1), 1e-6)
    graph = coo_matrix((length, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    n_comp, label = connected_components(graph, directed=False)
    size = np.bincount(label, minlength=n_comp)
    mst = minimum_spanning_tree(graph).tocoo()
    keep = size[label[mst.row]] >= args.min_galaxies
    log(f'astra filaments: {n:,} Filament galaxies near the slice, {int((size >= args.min_galaxies).sum()):,} '
        f'filaments with >= {args.min_galaxies} galaxies (r_link = {args.r_link:g} h^-1 Mpc)')
    return np.column_stack([fil[mst.row[keep]], fil[mst.col[keep]]])


def voidfinder_galaxies(args, chunk=5_000_000):
    path = args.cache_dir / f'voidfinder_wall_v2_{slice_tag(args)}.npy'
    if path.exists() and not args.rebuild_cache:
        return np.load(path)
    parts = []
    with fitsio.FITS(str(VOIDFINDER)) as f:
        hdu = f['WALL']
        n = hdu.get_nrows()
        for a in range(0, n, chunk):
            w = hdu.read(rows=np.arange(a, min(a + chunk, n)))
            d, ra, dec = sky(args, np.column_stack([w['x'], w['y'], w['z']]))
            m = in_slice(args, d, ra, dec)
            part = np.zeros(int(m.sum()), dtype=[('D', 'f4'), ('RA', 'f4'), ('DEC', 'f4')])
            part['D'], part['RA'], part['DEC'] = d[m], ra[m], dec[m]
            parts.append(part)
    out = np.concatenate(parts)
    log(f'VoidFinder: {len(out):,} of {n:,} input galaxies in the slice')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def voids(args):
    """using maximal spheres that cut the slice"""
    m = fitsio.read(str(VOIDFINDER), ext='MAXIMALS', columns=['x', 'y', 'z', 'radius', 'edge'])
    d, ra, dec = sky(args, np.column_stack([m['x'], m['y'], m['z']]))
    R = np.asarray(m['radius'], dtype=np.float64)
    if args.void_mode == 'section':
        delta = np.deg2rad(dec - args.dec0)
        s = d * np.sin(delta)
        keep = np.abs(s) < R
        dc, rad = d * np.cos(delta), np.sqrt(np.clip(R ** 2 - s ** 2, 0, None))
    else:
        keep = np.abs(dec - args.dec0) <= 0.5 * args.dec_width
        dc, rad = d, R
    keep &= ((m['edge'] <= args.void_max_edge) & (rad >= args.min_void_radius)
             & (dc + rad >= args.rmin) & (dc - rad <= args.rmax))
    log(f'VoidFinder: {len(m):,} voids, {int(keep.sum()):,} cut the slice ({args.void_mode}), '
        f'radius {rad[keep].min():.1f}..{rad[keep].max():.1f} h^-1 Mpc')
    return dc[keep], ra[keep], rad[keep]


def spines(args):
    """DisPerSE segments with both ends near the slice: (n, 2 ends, [RA, d])."""
    seg = np.asarray(segments(args.sample, args.cache_dir))
    du, rau, decu = sky(args, seg[:, :3])
    dv, rav, decv = sky(args, seg[:, 3:])
    m = in_slice(args, du, rau, decu) & in_slice(args, dv, rav, decv)
    log(f'DisPerSE: {len(seg):,} spine segments, {int(m.sum()):,} inside the slice')
    return np.stack([np.column_stack([rau[m], du[m]]), np.column_stack([rav[m], dv[m]])], axis=1)


# ------------------------------------------------------------------------------------------- drawing the act plot
def sector_clip(ax, theta0, theta1, rmin, rmax, n=300):
    """invisible patch of the sector theta0..theta1 [rad], rmin..rmax, to clip the artists of a sector."""
    t = np.linspace(theta0, theta1, n)
    verts = np.concatenate([np.column_stack([t, np.full(n, rmax)]),
                            np.column_stack([t[::-1], np.full(n, max(rmin, 1e-6))])])
    patch = PathPatch(MPath(np.vstack([verts, verts[:1]]), closed=True), transform=ax.transData,
                      facecolor='none', edgecolor='none')
    ax.add_patch(patch)
    return patch


def wedge_extent(tmin, tmax, rin=0.0):
    t = np.deg2rad(np.concatenate([np.linspace(tmin, tmax, 721), [tmin, tmax]]))
    x = np.concatenate([-np.sin(t), -rin * np.sin(t)])
    y = np.concatenate([np.cos(t), rin * np.cos(t)])
    return x.max() - x.min(), y.max() - y.min()


def circles(theta, dc, rad, cosdec, n=90):
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = theta[:, None] + rad[:, None] * np.cos(phi) / (dc[:, None] * cosdec)
    r = dc[:, None] + rad[:, None] * np.sin(phi)
    return np.stack([t, r], axis=-1)


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    ra_lo, ra_hi = args.ra_range
    ra_c = 0.5 * (ra_lo + ra_hi)
    theta_of = lambda ra: np.deg2rad(np.asarray(ra) - ra_c)
    tmin, tmax = ra_lo - ra_c, ra_hi - ra_c

    bounds = np.linspace(ra_hi, ra_lo, 4)
    sectors = {m: (bounds[i + 1], bounds[i]) for i, m in enumerate(args.order)}
    cosdec = np.cos(np.deg2rad(args.dec0))
    rng = np.random.default_rng(0)

    gal = sample_galaxies(args)
    inside = gal[gal['IN']]


    ext_w, ext_h = wedge_extent(tmin, tmax, args.rmin / args.rmax)
    ww = args.wedge_width
    wh = ww * ext_h / ext_w
    box = ww * max(ext_w, ext_h) / ext_w

    side, bottom, top = 1.0, (1.15 if args.method_names else 0.85), 0.8
    fw, fh = ww + 2 * side, bottom + wh + top
    fig = plt.figure(figsize=(fw, fh))
    cx, cy = side + 0.5 * ww, bottom + 0.5 * wh
    ax = fig.add_axes(((cx - 0.5 * box) / fw, (cy - 0.5 * box) / fh, box / fw, box / fh), projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(1)
    ax.set_thetamin(tmin)
    ax.set_thetamax(tmax)
    ax.set_rorigin(0.0)
    ax.set_ylim(args.rmin, args.rmax)
    ax.spines['polar'].set(color='k', linewidth=1.1)
    for edge in ('start', 'end', 'inner'):
        if edge in ax.spines:
            ax.spines[edge].set(color='k', linewidth=1.1)

    for method, (lo, hi) in sectors.items():
        clip = sector_clip(ax, theta_of(lo), theta_of(hi), args.rmin, args.rmax)
        g = inside[(inside['RA'] >= lo) & (inside['RA'] <= hi)]
        artists = []
        if method == 'astra':
            g = g[rng.permutation(len(g))]
            g = g[np.argsort(g['CLASS'], kind='stable')]   # knots on top -> voids at the bottom
            if args.astra_color == 'r':
                r, thresholds = astra_r(args, g['ROW'])
                r_scatter = ax.scatter(theta_of(g['RA']), g['D'], s=args.point_size, linewidths=0, c=r,
                                       cmap=args.cmap, norm=R_NORM, rasterized=True, zorder=2)
                artists.append(r_scatter)
                info = (f'r (iteration {args.r_iteration}) 5/50/95% = '
                        + '/'.join(f'{q:.2f}' for q in np.percentile(r, [5, 50, 95])))
            else:
                artists.append(ax.scatter(theta_of(g['RA']), g['D'], s=args.point_size, linewidths=0,
                                          c=np.array(CLASS_COLORS)[g['CLASS']], rasterized=True, zorder=2))
                frac = np.bincount(g['CLASS'], minlength=4) / max(len(g), 1)
                info = ', '.join(f'{n} {f:.1%}' for n, f in zip(CLASS_NAMES, frac))
            n_edges = 0
            if args.astra_filaments:
                e = astra_filaments(args, gal)
                ra_e, d_e = gal['RA'][e], gal['D'][e]
                ok = gal['IN'][e].all(axis=1) & ((ra_e >= lo - 2) & (ra_e <= hi + 2)).all(axis=1)
                lines = np.stack([theta_of(ra_e[ok]), d_e[ok]], axis=-1)
                artists.append(LineCollection(lines, colors=ASTRA_FIL_COLOR, linewidths=args.astra_fil_lw,
                                              alpha=0.9, zorder=3, capstyle='round'))
                n_edges = int(ok.sum())
            log(f'astra sector: {len(g):,} galaxies, {info}, {n_edges:,} filament MST edges')
        elif method == 'disperse':
            artists.append(ax.scatter(theta_of(g['RA']), g['D'], s=args.gray_size, c=GRAY_LIGHT,
                                      linewidths=0, rasterized=True, zorder=1))
            seg = spines(args)
            ok = ((seg[:, :, 0] >= lo - 2) & (seg[:, :, 0] <= hi + 2)).all(axis=1)
            lines = np.stack([theta_of(seg[ok, :, 0]), seg[ok, :, 1]], axis=-1)
            artists.append(LineCollection(lines, colors=SPINE_COLOR, linewidths=args.spine_lw, alpha=0.95, zorder=3,
                                          capstyle='round', joinstyle='round'))
            log(f'disperse sector: {len(g):,} galaxies, {int(ok.sum()):,} spine segments')
        else:
            if args.void_galaxies == 'voidfinder':
                w = voidfinder_galaxies(args)
                w = w[(w['RA'] >= lo) & (w['RA'] <= hi)]
                if args.void_slab > 0:
                    w = w[np.abs(w['D'] * np.sin(np.deg2rad(w['DEC'] - args.dec0))) <= 0.5 * args.void_slab]
                artists.append(ax.scatter(theta_of(w['RA']), w['D'], s=args.voidfinder_size, c=GRAY_LIGHT,
                                          linewidths=0, rasterized=True, zorder=1))
            else:
                artists.append(ax.scatter(theta_of(g['RA']), g['D'], s=args.gray_size, c=GRAY_LIGHT,
                                          linewidths=0, rasterized=True, zorder=1))
            dc, ra, rad = voids(args)
            pad = np.rad2deg(rad / np.maximum(dc, 1.0)) / cosdec
            ok = (ra + pad >= lo) & (ra - pad <= hi)
            polys = circles(theta_of(ra[ok]), dc[ok], rad[ok], cosdec)
            artists.append(PolyCollection(polys, facecolors=to_rgba(VOID_FACE, args.void_alpha), edgecolors='none',
                                          zorder=2))
            artists.append(PolyCollection(polys, facecolors='none', edgecolors=VOID_EDGE, linewidths=0.8, zorder=3))
            log(f'void sector: {len(artists[0].get_offsets()):,} galaxies, {int(ok.sum()):,} voids')
        for a in artists:
            if a.axes is None:
                ax.add_collection(a)
            a.set_clip_path(clip)

        tm = float(theta_of(0.5 * (lo + hi)))
        ux, uy = -np.sin(tm), np.cos(tm)          # outward direction on the page
        ax.text(tm, args.rmax, METHOD_LABELS[method], fontsize=18, color=TEXT, clip_on=False, ha='center',
                va='bottom', rotation=np.rad2deg(tm), rotation_mode='anchor',
                transform=offset_copy(ax.transData, fig, 4 * ux, 4 * uy, units='points'))

    t_left, t_right = np.deg2rad(tmax), np.deg2rad(tmin)
    r_side = args.rmin + 0.6 * (args.rmax - args.rmin)
    places = [(t_left, r_side, -np.cos(t_left), -np.sin(t_left), 'right', 'center'),
              (0.0, args.rmin, 0.0, -1.0, 'center', 'top'),
              (t_right, r_side, np.cos(t_right), np.sin(t_right), 'left', 'center')]
    for method, (t, r, nx, ny, ha, va) in zip(args.order if args.method_names else [], places):
        ax.text(t, r, rf'\textbf{{{METHOD_NAMES[method]}}}', fontsize=15, color=TEXT, ha=ha, va=va,
                clip_on=False, transform=offset_copy(ax.transData, fig, 9 * nx, 9 * ny, units='points'))

    reach = args.rmax + (SEPARATOR_OVERSHOOT_PT / 72.0) * args.rmax / (ww / ext_w)
    for b in bounds[1:-1]:
        ax.plot([theta_of(b)] * 2, [args.rmin, reach], color='0.45', lw=0.9, ls=(0, (5, 3)), zorder=5,
                clip_on=False)

    if args.ticks:
        ax.set_xticks(theta_of(bounds))
        ax.set_xticklabels([rf'${(b % 360):g}^\circ$' for b in bounds])
        ax.xaxis.grid(False)
        ax.grid(color='#e3e3e3', lw=0.5, ls=(0, (2, 3)))
        rt = np.arange(np.ceil(args.rmin / args.r_tick_step),
                       np.floor(args.rmax / args.r_tick_step) + 1) * args.r_tick_step
        rt = rt[rt > args.rmin]
        ax.set_yticks(rt)
        ax.set_yticklabels([])
        ax.tick_params(axis='x', labelsize=10, colors='0.4', pad=SEPARATOR_OVERSHOOT_PT + 2)
        nx, ny = np.cos(t_right), np.sin(t_right)
        for t in rt:
            ax.annotate('', xy=(t_right, t), xytext=(4 * nx, 4 * ny), textcoords='offset points',
                        arrowprops=dict(arrowstyle='-', lw=0.8, color='0.4', shrinkA=0, shrinkB=0))
            ax.annotate(rf'${t:g}$', xy=(t_right, t), xytext=(7 * nx, 7 * ny), textcoords='offset points',
                        fontsize=10, color='0.4', ha='left', va='top', annotation_clip=False)
        rot = np.rad2deg(t_right) + 90.0
        ax.annotate(rf'$d\ [{UNIT}]$', xy=(t_right, 0.5 * (rt[0] + rt[-1])), xytext=(26 * nx, 26 * ny),
                    textcoords='offset points', fontsize=12, color='0.3', ha='center', va='center',
                    rotation=rot, rotation_mode='anchor', annotation_clip=False)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = [], []
    if 'astra' in sectors and args.astra_color == 'class':
        handles += [Line2D([0], [0], ls='none', marker='o', ms=6, mew=0, color=c) for c in CLASS_COLORS]
        labels += list(CLASS_NAMES)
    handles += [Line2D([0], [0], color=SPINE_COLOR, lw=1.4),
                Patch(facecolor=to_rgba(VOID_FACE, args.void_alpha), edgecolor=VOID_EDGE, linewidth=0.8)]
    labels += ['Filament skeleton' if args.astra_filaments else 'DisPerSE spine', 'VoidFinder void']
    center = '' if args.dec0 == 0 else rf',\ \delta_0={args.dec0:g}^\circ'
    depth = rf'd<{args.rmax:g}' if args.rmin == 0 else rf'{args.rmin:g}<d<{args.rmax:g}'
    caption = (rf'$M_r<{SAMPLES[args.sample]:g},\ \Delta\delta={args.dec_width:g}^\circ{center},\ '
               rf'{depth}\,{UNIT}$')
    leg = fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.12 / fh), ncol=len(handles),
                     fontsize=12, frameon=False, columnspacing=1.4, handletextpad=0.35, handlelength=1.3,
                     title=caption, title_fontsize=11.5)
    leg.get_title().set_color('0.4')
    if 'astra' in sectors and args.astra_color == 'r':
        cax = fig.add_axes((0.35 / fw, 0.45 / fh, 1.8 / fw, 0.11 / fh))
        cbar = fig.colorbar(r_scatter, cax=cax, orientation='horizontal')
        cbar.set_ticks([-1, 0, 1])
        cbar.ax.tick_params(labelsize=11, colors=TEXT, length=2, pad=2)
        cbar.outline.set_linewidth(0.6)
        for t in thresholds:
            cax.axvline(t, color='k', lw=0.8, ls=(0, (2, 1.5)))
        it = r'\langle r\rangle' if args.r_iteration == 'mean' else 'r'
        cax.set_title(rf'ASTRA ${it}$', fontsize=12, color=TEXT, loc='left', pad=4)

    name = f'cubic_wedge_methods_s{args.sample}_{"_".join(args.order)}_{slice_tag(args)}'
    name += '' if args.astra_color == 'class' else '_r'
    name += '_fil' if args.astra_filaments else ''
    name += '' if args.void_mode == 'section' else '_projected'
    for ext in ('png', 'pdf'):
        fig.savefig(args.outdir / f'{name}.{ext}', dpi=args.dpi)
    plt.close(fig)
    log(f'saved {args.outdir / name}.png (+ .pdf)')


if __name__ == '__main__':
    main()