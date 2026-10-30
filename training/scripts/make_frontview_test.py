"""
make_frontview_test.py - writes real objects (points as float32, the way lidar_scan3d holds them) and the pictures
frontview.py makes of them, for frontview_test.cpp to compare with the C++ copy bit for bit.

  python make_frontview_test.py insan3.rec.txt bos3.rec.txt ... --out fv_test.bin

fv_test.bin: int32 count, then per object: float64 a b c, int32 n, n*3 float32 xyz, 2*48*32 float32 picture
"""
import argparse
import struct

import numpy as np

from frontview import front_view
from rec_to_npz import read_rec

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", default="fv_test.bin")
a = ap.parse_args()
objs = []
for f in a.files:
    for _, _, _, g, P in read_rec(f):
        P32 = P.astype(np.float32)                       # as in the scanner's memory
        img = front_view(P32.astype(np.float64), g)       # exactly what training does with such points
        objs.append((g, P32, img.astype(np.float32)))
with open(a.out, "wb") as f:
    f.write(struct.pack("<i", len(objs)))
    for g, P32, img in objs:
        f.write(struct.pack("<dddi", *g, len(P32)))
        f.write(P32.tobytes())
        f.write(img.tobytes())
print(f"{len(objs)} objects -> {a.out}  (points per object {min(len(o[1]) for o in objs)} .. {max(len(o[1]) for o in objs)})")
