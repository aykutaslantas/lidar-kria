"""
frontview.py - turns ONE cluster of lidar points into the small picture the classifier looks at.

THIS IS THE CONTRACT between training and the board: lidar_scan3d.cpp must do exactly the same (it will get a
C++ copy of this function for the record mode and for the classifier). Change it here = change it there too.

The picture is the cluster seen from the lidar, standing on the ground:
  columns = sideways (perpendicular to the line from the lidar to the cluster), CELL_M per column, centred on
            the cluster
  rows    = height above the ground, CELL_M per row, row 0 = the ground ... row H-1 = H*CELL_M high
  channel 0 = 1 where there is at least one point
  channel 1 = how far behind (+) or in front of (-) the cluster's middle the nearest point of that cell is,
              divided by DEPTH_M and cut to -1 .. +1 (0 where empty)
All in metres, so a person looks about the same at 1 m and at 3 m (only sparser further away).
"""
import numpy as np

CELL_M = 0.05      # 5 cm per pixel
W, H = 32, 48      # 1.6 m wide, 2.4 m high
DEPTH_M = 0.5      # depth scale: +-0.5 m maps to +-1


def front_view(pts, ground=(0.0, 0.0, 0.0)):
    """pts: (N,3) x ahead, y left, z up, lidar at the origin. ground: plane z = a*x + b*y + c.
    Returns float32 array (2, H, W)."""
    a, b, c = ground
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    h = z - (a * x + b * y + c)                          # height above the ground
    th = np.arctan2(y.mean(), x.mean())                  # direction from the lidar to the cluster
    u = -np.sin(th) * x + np.cos(th) * y                 # sideways
    d = np.cos(th) * x + np.sin(th) * y                  # away from the lidar
    col = np.floor((u - np.median(u)) / CELL_M + W / 2).astype(np.int64)
    row = np.floor(h / CELL_M).astype(np.int64)
    dep = np.clip((d - np.median(d)) / DEPTH_M, -1.0, 1.0)
    ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    img = np.zeros((2, H, W), np.float32)
    near = np.full((H, W), np.inf, np.float32)
    np.minimum.at(near, (row[ok], col[ok]), dep[ok].astype(np.float32))   # the nearest point per cell
    hit = np.isfinite(near)
    img[0][hit] = 1.0
    img[1][hit] = near[hit]
    return img
