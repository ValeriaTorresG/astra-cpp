"""
reads the cubic box catalog once, in chunks (the source is ~12 GB, 232m rows),
and writes one file per threshold with the rows that have R_MAG_ABS < cut:

    BGS_box_ph000_1.fits   M_r < -19.3
    BGS_box_ph000_2.fits   M_r < -20.1
    BGS_box_ph000_3.fits   M_r < -21.35
"""
import argparse
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import fitsio
import numpy as np

DATA = Path('/global/cfs/cdirs/desi/users/vtorresg/astra-mocks-kp/data/cubicbox')
SRC = DATA / 'BGS_box_ph000.fits'
OUT_DIR = DATA / 'subsamples'
MAG_COL = 'R_MAG_ABS'
CUTS = (-19.3, -20.1, -21.35)  # subsample i+1 has MAG_COL < CUTS[i]

# keywords that fitsio regenerates from the dtype, or that this script rewrites
SKIP = re.compile(r'^(XTENSION|BITPIX|NAXIS\d*|PCOUNT|GCOUNT|TFIELDS|EXTNAME|'
                  r'T(TYPE|FORM|UNIT|DIM|NULL|SCAL|ZERO|DISP)\d+|CREATOR|DATE)$')


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def key(name, value, comment=''):
    return {'name': name, 'value': value, 'comment': comment}


def header_for(src_hdr, i, cut, max_rows):
    keys = [r for r in src_hdr.records() if r.get('name') and not SKIP.match(r['name'])]
    keys += [
        key('SUBSAMP', i, f'subsample {i} of {len(CUTS)} (nested, brighter = higher)'),
        key('MAGCOL', MAG_COL, 'column used for the magnitude cut'),
        key('MAGCUT', cut, f'rows with {MAG_COL} < MAGCUT'),
        key('CREATOR', 'astra-cpp kp_data/subsample_cubicbox.py'),
        key('DATE', datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S'), 'UTC'),
    ]
    if max_rows:
        keys.append(key('TESTROWS', max_rows, 'TEST: only the first rows of the source'))
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', type=Path, default=SRC)
    p.add_argument('--out-dir', type=Path, default=OUT_DIR)
    p.add_argument('--chunk-rows', type=int, default=10_000_000)
    p.add_argument('--max-rows', type=int, default=0, help='only the first rows (for tests)')
    p.add_argument('--overwrite', action='store_true', help='replace outputs that already exist')
    args = p.parse_args()

    stem = args.src.name.removesuffix('.fits')
    outs = [args.out_dir / f'{stem}_{i}.fits' for i in range(1, len(CUTS) + 1)]
    existing = [o for o in outs if o.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f'already exist (use --overwrite): {", ".join(map(str, existing))}')
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    with fitsio.FITS(str(args.src)) as fin:
        hdu = fin[1]
        n_src = hdu.get_nrows()
        n_read = min(n_src, args.max_rows) if args.max_rows else n_src
        src_hdr = hdu.read_header()
        extname = hdu.get_extname() or 'CATALOG'
        dtype = hdu.get_rec_dtype()[0]
        log(f'{args.src}: {n_src} rows, reading {n_read} in chunks of {args.chunk_rows}')

        tmps = [o.with_name(o.name + '.tmp') for o in outs]
        writers, counts = [], [0] * len(CUTS)
        try:
            for i, (tmp, cut) in enumerate(zip(tmps, CUTS), start=1):
                f = fitsio.FITS(str(tmp), 'rw', clobber=True)
                f.create_table_hdu(dtype=dtype, extname=extname)
                f[-1].write_keys(header_for(src_hdr, i, cut, args.max_rows))
                writers.append(f)

            for start in range(0, n_read, args.chunk_rows):
                stop = min(start + args.chunk_rows, n_read)
                rows = hdu[start:stop]
                mag = rows[MAG_COL]
                for k, cut in enumerate(CUTS):
                    sel = rows[mag < cut]
                    if len(sel):
                        writers[k][-1].append(sel)
                    counts[k] += len(sel)
                log(f'{stop}/{n_read} rows ({time.monotonic() - t0:.0f} s) | '
                    + ' '.join(f'_{k + 1}: {c}' for k, c in enumerate(counts)))
            for f in writers:
                f.close()

            for tmp, out, n, cut in zip(tmps, outs, counts, CUTS):
                with fitsio.FITS(str(tmp)) as f:
                    got = f[1].get_nrows()
                if got != n:
                    raise IOError(f'{tmp}: {got} rows on disk, expected {n}')
                os.replace(tmp, out)
                log(f'{MAG_COL} < {cut}: {n} rows ({n / n_read:.2%}) -> {out}')
        finally:
            for f in writers:
                f.close()
            for tmp in tmps:
                tmp.unlink(missing_ok=True)
    log(f'done in {time.monotonic() - t0:.0f} s')


if __name__ == '__main__':
    main()
