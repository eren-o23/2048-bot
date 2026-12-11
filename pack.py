"""Shrink weights6.bin (268 MB) into weights6.bin.gz (about 43 MB) for the web page.

  python pack.py [weights6.bin]

Each float32 weight is rounded to 5 mantissa bits and stored as its top 16 bits, then gzipped.
Over 1,000 games this plays as well as the full weights (4 mantissa bits doesn't)."""
import gzip
import sys

import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else 'weights6.bin'
u = np.fromfile(src, '<u4')
top = ((u + (1 << 17)) >> 18 << 2).astype('<u2')  # round off 18 low bits, keep the top 16
open(src + '.gz', 'wb').write(gzip.compress(top.tobytes(), 9))
print(f'wrote {src}.gz')
