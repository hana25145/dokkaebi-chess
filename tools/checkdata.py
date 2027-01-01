"""Sanity check of training files: python3 checkdata.py file.bin ..."""
import sys
import numpy as np
T = np.dtype([("occ", "<u8"), ("pcs", "u1", 16), ("score", "<i2"), ("result", "u1"), ("stm", "u1"), ("pad", "u1", 4)])
for path in sys.argv[1:]:
    size = np.memmap(path, "u1", "r").size
    d = np.fromfile(path, T, count=size // 32)
    n = np.bitwise_count(d["occ"])
    nib = np.stack([d["pcs"] & 15, d["pcs"] >> 4], 2).reshape(len(d), 32)
    used = np.arange(32) < n[:, None]
    ok = (n >= 2) & (n <= 32) & (d["result"] <= 2) & (d["stm"] <= 1) & (d["pad"] == 0).all(1)
    ok &= ((nib == 5) & used).sum(1) == 1
    ok &= ((nib == 11) & used).sum(1) == 1
    ok &= (nib < 12).all(1) & ((nib == 0) | used).all(1)
    print(f"{path}: {len(d)} positions, {100 * ok.mean():.4f}% valid, tail {size % 32} bytes, "
          f"W/D/L {[int((d['result'] == r).sum()) for r in (2, 1, 0)]}, mean |score| {np.abs(d['score'].astype(int)).mean():.0f}")
