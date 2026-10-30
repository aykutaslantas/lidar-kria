"""
rec_to_npz.py - turns the record files of lidar_scan3d (record=human / record=other) into training pictures.

  python rec_to_npz.py bos1.rec.txt insan1.rec.txt bos2.rec.txt insan2.rec.txt ... --out real_train.npz --sheet kontrol.png

LABELS: "empty room difference"
  insanK.rec.txt  (record=human)  is compared with the empty room of the same place, bosK.ply + bosK.rec.txt
                  (record=other, same folder, same number K, the scanner NOT moved in between):
                    an object whose points are mostly NEW (not in the empty room)  -> 1 person
                    an object whose points were nearly all there before            -> 0 not a person (furniture)
                    in between, or a new piece too small / too low to be a person -> left out (unknown)
                  So any number of people, standing or sitting, is found; the label written by the scanner is
                  not used.
  any other file  (bosK, or record=other in general): its own labels; only 0 (not a person) is used.
--drop file:sample,...   leaves out samples found wrong on the check sheet (e.g. not sure what it is);
--other file:sample,...  sets them to "not a person" (e.g. a chair moved during the record: a good hard negative).
Every object becomes one front-view picture (frontview.py, the same as for the synthetic data); objects with
fewer than 8 filled cells are left out.
Output: X (N,2,48,32) float32, y (N,) int64, src (N,) "file:sample" -> the same layout as synthetic_*.npz.
"""
import argparse
import os
import re

import numpy as np
from scipy.spatial import cKDTree

from frontview import front_view

NEW_PERSON = 0.5    # at least this share of new points -> person
NEW_OTHER = 0.15    # at most this share -> not a person
MIN_TOP_M = 0.8     # a "person" must reach this high above the ground (crouching ~1 m) ...
MIN_PTS = 60        # ... and have this many points (smaller new bits are pieces: unknown) ...
MIN_EXT_M = 0.6     # ... and be this tall from its lowest to its highest point (a head above a table: unknown) ...
MIN_PIX = 40        # ... and fill this many cells of the picture


def read_rec(path):
    """yields (sample, label, sweep, ground (a,b,c), points (n,3))"""
    with open(path) as f:
        while True:
            head = f.readline()
            if not head:
                return
            p = head.split()
            if not p or p[0] != "S":
                continue
            sample, label, sweep = int(p[1]), int(p[2]), int(p[3])
            ga, gb, gc, n = float(p[8]), float(p[9]), float(p[10]), int(p[11])
            pts = np.array([[float(v) for v in f.readline().split()] for _ in range(n)], np.float64).reshape(-1, 3)
            if len(pts) == n:                       # a block cut off by a pulled plug is skipped
                yield sample, label, sweep, (ga, gb, gc), pts


def read_ply_xyz(path):
    with open(path) as f:
        n = 0
        for line in f:
            if line.startswith("element vertex"):
                n = int(line.split()[2])
            if line.strip() == "end_header":
                break
        return np.array([[float(v) for v in f.readline().split()[:3]] for _ in range(n)], np.float64).reshape(-1, 3)


def empty_room(rec_path):
    """all points of the empty room: its .ply (the whole last map) + every object of every sweep"""
    pts = [P for _, _, _, _, P in read_rec(rec_path)]
    ply = rec_path[:-len(".rec.txt")] + ".ply"
    if os.path.exists(ply):
        pts.append(read_ply_xyz(ply))
    return cKDTree(np.concatenate(pts))


def new_share(tree, P):
    """share of the points of P with no empty-room point near them (5% of the distance, at least 8 cm)"""
    r = np.linalg.norm(P, axis=1)
    rad = np.maximum(0.08, 0.05 * r)
    d, _ = tree.query(P, distance_upper_bound=0.3)
    return float(np.mean(d > rad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="real_train.npz")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--drop", default="", help="samples to leave out: file:sample,...")
    ap.add_argument("--other", default="", help="samples that are not a person: file:sample,...")
    a = ap.parse_args()
    drop = set(s.strip() for s in a.drop.split(",") if s.strip())
    other = set(s.strip() for s in a.other.split(",") if s.strip())

    X, y, src, info = [], [], [], []
    for path in a.files:
        name = os.path.basename(path)
        m = re.match(r"insan(\w*?)\.rec\.txt$", name)
        tree = None
        if m:
            bos = os.path.join(os.path.dirname(path), f"bos{m.group(1)}.rec.txt")
            if not os.path.exists(bos):
                print(f"{name}: no {os.path.basename(bos)} next to it (the empty room of the same place): skipped")
                continue
            tree = empty_room(bos)
        n_p = n_o = n_unk = n_skip = 0
        moved = []
        for sample, label, sweep, g, pts in read_rec(path):
            key = f"{name}:{sample}"
            share = np.nan
            if tree is not None:
                share = new_share(tree, pts)
                h = pts[:, 2] - (g[0] * pts[:, 0] + g[1] * pts[:, 1] + g[2])
                if len(pts) > 2000:                             # the walls: should all be "old"
                    moved.append(share)
                if share >= NEW_PERSON and h.max() >= MIN_TOP_M and len(pts) >= MIN_PTS \
                        and np.ptp(h) >= MIN_EXT_M and front_view(pts, g)[0].sum() >= MIN_PIX:
                    label = 1
                elif share <= NEW_OTHER:
                    label = 0
                else:
                    label = -1
            elif label == 1:
                label = -1                                      # without an empty room: not trusted
            if key in other:
                label = 0
            if label < 0:
                n_unk += 1
                continue
            if key in drop:
                n_skip += 1
                continue
            img = front_view(pts, g)
            if img[0].sum() < 8:
                n_skip += 1
                continue
            X.append(img); y.append(label); src.append(key); info.append(share)
            n_p += label == 1; n_o += label == 0
        print(f"{name}: {n_p} people, {n_o} other, {n_unk} unknown (left out), {n_skip} dropped/too small")
        if moved and np.median(moved) > 0.2:
            print(f"   WARNING: {np.median(moved):.0%} of the walls are not where they were in the empty room: "
                  f"was the scanner moved? The labels of {name} are not reliable.")
    if not y:
        print("nothing to save")
        return
    X = np.stack(X).astype(np.float32); y = np.array(y, np.int64); src = np.array(src)
    np.savez_compressed(a.out, X=X, y=y, src=src)
    print(f"saved {a.out}: {len(y)} pictures ({int(y.sum())} people, {int((y == 0).sum())} other)")

    if a.sheet:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        idx = list(np.where(y == 1)[0]) + list(np.where(y == 0)[0][:max(16, 96 - int(y.sum()))])
        idx = idx[:192]
        cols = 16
        rows = max(1, (len(idx) + cols - 1) // cols)
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.0, rows * 1.8), squeeze=False)
        for ax in axs.ravel():
            ax.axis("off")
        for ax, i in zip(axs.ravel(), idx):
            ax.imshow(np.where(X[i, 0] > 0, X[i, 1], np.nan), origin="lower", cmap="viridis", vmin=-1, vmax=1)
            f, s = src[i].rsplit(":", 1)
            f = f.replace(".rec.txt", "")
            sh = "" if np.isnan(info[i]) else f" {info[i]:.0%}"
            ax.set_title(f"{'P' if y[i] else 'o'} {f}:{s}{sh}", fontsize=6, color="red" if y[i] else "k")
        fig.suptitle("P = labelled person, o = not a person (% = share of new points). Wrong ones: --drop file:sample",
                     fontsize=9)
        plt.tight_layout()
        plt.savefig(a.sheet, dpi=90)
        print(f"check sheet: {a.sheet}")


if __name__ == "__main__":
    main()
