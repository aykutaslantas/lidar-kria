"""
sim_dataset.py - SYNTHETIC training data for "is this cluster a person?", made with a digital twin of OUR scanner.

A random room is filled with random people and random other things, then scanned the way the real scanner scans
(YDLIDAR X2 on its side, ~1.44 deg between samples in a turn, panned by the servo, 4.5 cm offset, range noise).
The points then go through the same steps as in lidar_scan3d.cpp: the ground is cut away, lonely points are
dropped, touching points are joined into clusters, and clusters with >= 25 points nearer than 2.5 m are kept.
Each kept cluster becomes one front-view picture (frontview.py) with its label: 1 = person, 0 = something else.

Run:  python sim_dataset.py --scenes 3000 --out synthetic.npz
"""
import argparse
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from frontview import front_view

# ---- the real scanner (keep in step with lidar_scan3d.cpp)
UP_DEG = -91.75            # the lidar angle that points up (only the relative geometry matters here)
OFFSET_M = -0.045          # the scan plane's offset from the servo axis
SAMPLE_DEG = 360.0 / 250   # ~250 samples per lidar turn
MIN_R, MAX_R = 0.25, 8.0
OBJ_MIN_PTS, OBJ_MAX_M = 25, 2.5
OBJ_LINK_ARC, OBJ_LINK_MIN, LINK_MAX = 0.03, 0.04, 0.15

PERSON, THING, ROOM, FLOOR = 1, 2, 3, 4   # what a ray hit


# ======================= shapes =======================
def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def frame_along(axis):
    """a rotation whose third column is the unit vector axis"""
    z = axis / np.linalg.norm(axis)
    t = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(t, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class Ellipsoid:
    def __init__(self, c, R, radii):
        self.c, self.R, self.r = np.asarray(c, float), np.asarray(R, float), np.asarray(radii, float)

    def hit(self, o, d):                                  # o (3,), d (N,3) -> t (N,), inf = no hit
        oo = (self.R.T @ (o - self.c)) / self.r
        dd = (d @ self.R) / self.r
        A = (dd * dd).sum(1); B = 2 * dd @ oo; C = oo @ oo - 1
        disc = B * B - 4 * A * C
        t = np.full(len(d), np.inf)
        ok = disc >= 0
        sq = np.sqrt(disc[ok])
        t1 = (-B[ok] - sq) / (2 * A[ok]); t2 = (-B[ok] + sq) / (2 * A[ok])
        t[ok] = np.where(t1 > 1e-6, t1, np.where(t2 > 1e-6, t2, np.inf))
        return t


def limb(p0, p1, r):
    """an ellipsoid from p0 to p1 with radius r (a capsule-like body segment)"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    return Ellipsoid((p0 + p1) / 2, frame_along(p1 - p0), (r, r, L / 2 + r * 0.6))


class Box:                                                # an upright box turned by yaw
    def __init__(self, c, half, yaw=0.0):
        self.c, self.h, self.R = np.asarray(c, float), np.asarray(half, float), rot_z(yaw)

    def hit(self, o, d):
        oo = self.R.T @ (o - self.c)
        dd = d @ self.R
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-self.h - oo) / dd; t2 = (self.h - oo) / dd
        tmin = np.nanmax(np.minimum(t1, t2), axis=1); tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        t = np.full(len(d), np.inf)
        ok = (tmax >= tmin) & (tmax > 1e-6)
        t[ok] = np.where(tmin[ok] > 1e-6, tmin[ok], tmax[ok])
        return t


class Cylinder:                                           # upright cylinder from z0 to z1
    def __init__(self, cx, cy, r, z0, z1):
        self.cx, self.cy, self.r, self.z0, self.z1 = cx, cy, r, z0, z1

    def hit(self, o, d):
        ox, oy = o[0] - self.cx, o[1] - self.cy
        A = d[:, 0] ** 2 + d[:, 1] ** 2; B = 2 * (ox * d[:, 0] + oy * d[:, 1]); C = ox * ox + oy * oy - self.r ** 2
        disc = B * B - 4 * A * C
        t = np.full(len(d), np.inf)
        ok = (disc >= 0) & (A > 1e-12)
        sq = np.sqrt(disc[ok])
        for tt in ((-B[ok] - sq) / (2 * A[ok]), (-B[ok] + sq) / (2 * A[ok])):
            z = o[2] + tt * d[ok, 2]
            good = (tt > 1e-6) & (z >= self.z0) & (z <= self.z1)
            cur = t[ok]
            t[ok] = np.where(good & (tt < cur), tt, cur)
        for zc in (self.z0, self.z1):                     # the caps
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = (zc - o[2]) / d[:, 2]
            px, py = ox + tt * d[:, 0], oy + tt * d[:, 1]
            good = (tt > 1e-6) & (px * px + py * py <= self.r ** 2)
            t = np.where(good & (tt < t), tt, t)
        return t


# ======================= people and things =======================
def make_person(rng, x, y, g):
    """a person standing on the ground (z = g) at (x, y), random size, build, pose and facing"""
    Hh = rng.uniform(1.50, 1.95) if rng.random() > 0.08 else rng.uniform(1.05, 1.50)   # sometimes a child
    w = rng.uniform(0.85, 1.30)                               # build / clothes
    yaw = rng.uniform(0, 2 * np.pi)
    pose = rng.choice(["stand", "stand", "walk", "arms_out", "arms_up", "hands_front", "crouch", "sit"])
    R = rot_z(yaw)
    P = lambda v: np.array([x, y, g]) + R @ np.asarray(v, float)   # body frame: x forward, y left, z up
    drop = {"crouch": 0.30, "sit": 0.26}.get(pose, 0.0) * Hh     # how much the hips go down
    hip_z, sh_z = 0.50 * Hh - drop, 0.81 * Hh - drop * 0.9
    parts = []
    parts.append(Ellipsoid(P([0, 0, 0.93 * Hh - drop * 0.9]), R, (0.075 * Hh, 0.065 * Hh, 0.075 * Hh)))   # head
    parts.append(Ellipsoid(P([0, 0, 0.68 * Hh - drop * 0.95]), R, (0.075 * Hh * w, 0.12 * Hh * w, 0.165 * Hh)))  # torso
    parts.append(Ellipsoid(P([0, 0, hip_z + 0.02 * Hh]), R, (0.07 * Hh * w, 0.10 * Hh * w, 0.06 * Hh)))  # hips
    parts.append(limb(P([0, 0, 0.84 * Hh - drop * 0.9]), P([0, 0, 0.90 * Hh - drop * 0.9]), 0.04 * Hh))   # neck
    # legs
    for s in (-1, 1):
        hip = [0, s * 0.055 * Hh, hip_z]
        if pose == "walk":
            k = [s * 0.07 * Hh, s * 0.06 * Hh, 0.28 * Hh]; f = [s * 0.10 * Hh, s * 0.06 * Hh, 0.04 * Hh]
        elif pose == "crouch":
            k = [0.22 * Hh, s * 0.09 * Hh, 0.30 * Hh]; f = [0.05 * Hh, s * 0.08 * Hh, 0.04 * Hh]
        elif pose == "sit":
            k = [0.24 * Hh, s * 0.07 * Hh, hip_z + 0.01 * Hh]; f = [0.25 * Hh, s * 0.07 * Hh, 0.04 * Hh]
        else:
            k = [0.01 * Hh, s * 0.06 * Hh, 0.28 * Hh]; f = [0, s * 0.065 * Hh, 0.04 * Hh]
        parts.append(limb(P(hip), P(k), 0.048 * Hh * w))
        parts.append(limb(P(k), P(f), 0.034 * Hh * w))
        parts.append(Ellipsoid(P([f[0] + 0.04 * Hh, f[1], 0.02 * Hh]), R, (0.07 * Hh, 0.025 * Hh, 0.02 * Hh)))   # foot
    # arms
    for s in (-1, 1):
        sh = [0, s * 0.105 * Hh * w, sh_z]                  # the shoulder joint, inside the torso's edge
        if pose == "arms_out":
            e = [0, s * 0.30 * Hh, sh_z]; h_ = [0, s * 0.46 * Hh, sh_z + 0.02 * Hh]
        elif pose == "arms_up" and s > 0:
            e = [0, s * 0.15 * Hh, sh_z + 0.17 * Hh]; h_ = [0, s * 0.15 * Hh, sh_z + 0.33 * Hh]
        elif pose == "hands_front":
            e = [0.10 * Hh, s * 0.14 * Hh, sh_z - 0.13 * Hh]; h_ = [0.24 * Hh, s * 0.08 * Hh, sh_z - 0.12 * Hh]
        elif pose == "walk":
            e = [-s * 0.06 * Hh, s * 0.14 * Hh, sh_z - 0.16 * Hh]; h_ = [-s * 0.10 * Hh, s * 0.14 * Hh, sh_z - 0.31 * Hh]
        else:
            e = [0, s * 0.15 * Hh * w, sh_z - 0.17 * Hh]; h_ = [0.02 * Hh, s * 0.15 * Hh * w, sh_z - 0.33 * Hh]
        parts.append(limb(P(sh), P(e), 0.032 * Hh * w))
        parts.append(limb(P(e), P(h_), 0.027 * Hh * w))
    extras = []
    if pose == "sit":                                          # sits on a chair
        extras += make_chair(rng, x - 0.02 * Hh * np.cos(yaw), y - 0.02 * Hh * np.sin(yaw), g, yaw, seat_h=hip_z - 0.04 * Hh)
    return parts, extras, 0.35


def make_chair(rng, x, y, g, yaw, seat_h=None):
    sh = seat_h if seat_h is not None else rng.uniform(0.40, 0.50)
    s = rng.uniform(0.20, 0.25)
    R = rot_z(yaw)
    P = lambda v: np.array([x, y, g]) + R @ np.asarray(v, float)
    parts = [Box(P([0, 0, sh]), (s, s, 0.03), yaw),
             Box(P([-s, 0, sh + rng.uniform(0.25, 0.45)]), (0.025, s, rng.uniform(0.18, 0.30)), yaw)]
    for dx in (-s + 0.02, s - 0.02):
        for dy in (-s + 0.02, s - 0.02):
            parts.append(Box(P([dx, dy, sh / 2]), (0.015, 0.015, sh / 2), yaw))
    return parts


def make_thing(rng, x, y, g):
    """something that is not a person; several are person-sized on purpose (the hard cases)"""
    kind = rng.choice(["box", "box", "tall_box", "chair", "chair", "table", "desk", "desk", "shelf", "pole", "bin",
                       "plant", "lamp", "coat"])
    yaw = rng.uniform(0, 2 * np.pi)
    R = rot_z(yaw)
    P = lambda v: np.array([x, y, g]) + R @ np.asarray(v, float)
    if kind == "desk":                                         # a desk, maybe with a screen and a chair back
        s, t, top = rng.uniform(0.3, 0.6), rng.uniform(0.2, 0.35), rng.uniform(0.70, 0.76)
        parts = [Box(P([0, 0, top]), (t, s, 0.015), yaw),
                 Box(P([0, -s + 0.02, top / 2]), (t, 0.015, top / 2), yaw),
                 Box(P([0, s - 0.02, top / 2]), (t, 0.015, top / 2), yaw)]
        if rng.random() < 0.6:                                 # a screen on it
            parts.append(Box(P([-t + 0.08, rng.uniform(-s / 2, s / 2), top + 0.2]), (0.02, rng.uniform(0.2, 0.3), 0.17), yaw))
        if rng.random() < 0.5:                                 # a chair pushed in
            parts += make_chair(rng, *(np.array([x, y]) + R[:2, :2] @ np.array([t + 0.15, 0])), g, yaw + np.pi)
        return parts, 0.65
    if kind == "shelf":                                        # an open shelf: side panels and boards
        w_, d_, hz = rng.uniform(0.3, 0.6), rng.uniform(0.15, 0.25), rng.uniform(0.5, 1.0)
        parts = [Box(P([0, -w_, hz]), (d_, 0.01, hz), yaw), Box(P([0, w_, hz]), (d_, 0.01, hz), yaw)]
        for k in range(int(rng.integers(3, 6))):
            parts.append(Box(P([0, 0, 2 * hz * k / 4 + 0.02]), (d_, w_, 0.01), yaw))
            if rng.random() < 0.5:                             # something on the board
                parts.append(Box(P([0, rng.uniform(-w_ / 2, w_ / 2), 2 * hz * k / 4 + 0.1]), (0.08, rng.uniform(0.05, 0.2), 0.08), yaw))
        return parts, 0.65
    if kind == "box":
        hx, hy, hz = rng.uniform(0.1, 0.5), rng.uniform(0.1, 0.5), rng.uniform(0.1, 0.6)
        return [Box((x, y, g + hz), (hx, hy, hz), yaw)], 0.4
    if kind == "tall_box":                                     # cabinet, fridge, door-size panel
        hx, hy, hz = rng.uniform(0.1, 0.35), rng.uniform(0.15, 0.45), rng.uniform(0.7, 1.0)
        return [Box((x, y, g + hz), (hx, hy, hz), yaw)], 0.4
    if kind == "chair":
        return make_chair(rng, x, y, g, yaw), 0.35
    if kind == "table":
        s, t, hz = rng.uniform(0.3, 0.6), rng.uniform(0.3, 0.5), rng.uniform(0.35, 0.40)
        R = rot_z(yaw)
        parts = [Box((x, y, g + 2 * hz), (s, t, 0.02), yaw)]
        for dx in (-s + 0.03, s - 0.03):
            for dy in (-t + 0.03, t - 0.03):
                q = np.array([x, y, g]) + R @ np.array([dx, dy, hz])
                parts.append(Box(q, (0.02, 0.02, hz), yaw))
        return parts, 0.65
    if kind == "pole":
        return [Cylinder(x, y, rng.uniform(0.02, 0.08), g, g + rng.uniform(1.0, 2.2))], 0.15
    if kind == "bin":
        return [Cylinder(x, y, rng.uniform(0.12, 0.3), g, g + rng.uniform(0.3, 1.0))], 0.3
    if kind == "plant":
        hp = rng.uniform(0.2, 0.5)
        return [Cylinder(x, y, rng.uniform(0.1, 0.2), g, g + hp),
                Ellipsoid((x, y, g + hp + rng.uniform(0.2, 0.6)), np.eye(3), rng.uniform(0.15, 0.4, 3))], 0.4
    if kind == "lamp":
        hz = rng.uniform(1.2, 1.8)
        return [Cylinder(x, y, 0.02, g, g + hz), Cylinder(x, y, 0.15, g, g + 0.03),
                Ellipsoid((x, y, g + hz + 0.1), np.eye(3), (0.18, 0.18, 0.13))], 0.25
    # coat stand with coats: roughly person-like height, the hardest negative
    hz = rng.uniform(1.5, 1.85)
    return [Cylinder(x, y, 0.025, g, g + hz),
            Ellipsoid((x, y, g + hz - 0.35), rot_z(yaw), (rng.uniform(0.12, 0.25), rng.uniform(0.15, 0.3), 0.35))], 0.3


# ======================= one scene =======================
def scan_scene(rng):
    lidar_h = rng.uniform(0.25, 1.2)                       # on a rover, a table, a tripod
    g = -lidar_h                                           # the floor's height in the lidar frame
    ceil = g + rng.uniform(2.4, 3.2)
    room = Box((rng.uniform(0.5, 2.0), rng.uniform(-1.0, 1.0), (g + ceil) / 2),
               (rng.uniform(2.5, 4.5), rng.uniform(1.8, 3.5), (ceil - g) / 2), rng.uniform(-0.3, 0.3))
    objects, kinds = [], []                                # each object: list of shapes
    placed = []

    def free_spot(rad):
        for _ in range(30):
            r_, a_ = rng.uniform(0.6, 2.6), rng.uniform(-0.8, 0.8)
            x_, y_ = r_ * np.cos(a_), r_ * np.sin(a_)
            if all(np.hypot(x_ - px, y_ - py) > rad + pr + 0.05 for px, py, pr in placed):
                placed.append((x_, y_, rad))
                return x_, y_
        return None

    for _ in range(rng.integers(0, 4)):                    # 0 .. 3 people
        p = free_spot(0.35)
        if p is None: continue
        parts, extras, _ = make_person(rng, p[0], p[1], g)
        objects.append(parts); kinds.append(PERSON)
        if extras: objects.append(extras); kinds.append(THING)
    for _ in range(rng.integers(1, 6)):                    # 1 .. 5 other things
        p = free_spot(0.4)
        if p is None: continue
        shapes, _ = make_thing(rng, p[0], p[1], g)
        objects.append(shapes); kinds.append(THING)

    # the scan: pan window, advance per turn, vertical window (tilt), all random within what we use
    pan_w = rng.choice([60.0, 90.0, 90.0, 120.0])
    adv = rng.uniform(0.6, 1.4)
    tilt = rng.choice([60.0, 90.0, 120.0, 120.0])
    pans = np.arange(-pan_w / 2, pan_w / 2, adv) + rng.uniform(0, adv)
    pts, labels, obj_id = [], [], []
    for pd in pans:
        pan = np.radians(pd + rng.normal(0, 0.05))
        e = np.arange(-180, 180, SAMPLE_DEG) + rng.uniform(0, SAMPLE_DEG)   # degrees from "up", this turn's phase
        e = e[(e > 0) & (np.abs(e - 90) <= tilt / 2)]                      # the window ahead
        er = np.radians(e)
        o = np.array([-OFFSET_M * np.sin(pan), OFFSET_M * np.cos(pan), 0.0])
        d = np.stack([np.sin(er) * np.cos(pan), np.sin(er) * np.sin(pan), np.cos(er)], axis=1)
        # we are inside the room box: the ray leaves it through a wall, the floor or the ceiling
        with np.errstate(divide="ignore", invalid="ignore"):
            oo = room.R.T @ (o - room.c); dd = d @ room.R
            t1 = (-room.h - oo) / dd; t2 = (room.h - oo) / dd
        t = np.nanmin(np.maximum(t1, t2), axis=1)
        what = np.full(len(d), ROOM); oid = np.full(len(d), -1)
        zf = o[2] + t * d[:, 2]
        what[np.abs(zf - g) < 1e-6] = FLOOR
        for k, (shapes, kind) in enumerate(zip(objects, kinds)):
            for s in shapes:
                ts = s.hit(o, d)
                closer = ts < t
                t = np.where(closer, ts, t); what[closer] = kind; oid[closer] = k
        r = t + rng.normal(0, 1, len(t)) * (0.008 + 0.012 * t)            # X2-like range noise
        keep = (r > MIN_R) & (r < MAX_R) & (rng.random(len(r)) > 0.03)   # a few lost echoes
        side = r * np.sin(er)
        P3 = np.stack([side * np.cos(pan) + o[0], side * np.sin(pan) + o[1], r * np.cos(er)], axis=1)
        pts.append(P3[keep]); labels.append(what[keep]); obj_id.append(oid[keep])
    return np.concatenate(pts), np.concatenate(labels), np.concatenate(obj_id), g, adv


def clusters_like_the_board(P, g, adv):
    """ground cut, lonely points dropped, touching points joined: as lidar_scan3d.cpp does"""
    r = np.linalg.norm(P, axis=1)
    on_ground = np.abs(P[:, 2] - g) < np.maximum(0.03, 0.015 * r)
    keep = ~on_ground
    tree = cKDTree(P)                                      # 3D outlier filter: >= 2 neighbours within ~3.5% of r
    rad = np.minimum(0.15, np.maximum(0.05, r * 0.035))
    cnt = tree.query_ball_point(P, rad, return_length=True) - 1
    keep &= cnt >= 2
    idx = np.where(keep)[0]
    Q, rq = P[idx], r[idx]
    arc = max(OBJ_LINK_ARC, 1.5 * np.radians(adv))
    link = np.minimum(LINK_MAX, np.maximum(OBJ_LINK_MIN, arc * rq))
    pairs = cKDTree(Q).query_pairs(LINK_MAX, output_type="ndarray")
    if len(pairs) == 0:
        return idx, np.arange(len(idx))
    dd = np.linalg.norm(Q[pairs[:, 0]] - Q[pairs[:, 1]], axis=1)
    pairs = pairs[dd < np.maximum(link[pairs[:, 0]], link[pairs[:, 1]])]
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(Q), len(Q)))
    _, lab = connected_components(A, directed=False)
    return idx, lab


def make_dataset(n_scenes, seed):
    rng = np.random.default_rng(seed)
    X, y, info = [], [], []
    skipped = 0
    for s in range(n_scenes):
        P, what, oid, g, adv = scan_scene(rng)
        idx, lab = clusters_like_the_board(P, g, adv)
        # how many points of each person survived the ground cut and the noise filter (all clusters together)
        alive = np.zeros(len(P), bool); alive[idx] = True
        person_total = {k: int(np.sum(alive & (oid == k) & (what == PERSON))) for k in np.unique(oid[what == PERSON])}
        for c in np.unique(lab):
            m = idx[lab == c]
            if len(m) < OBJ_MIN_PTS: continue
            Pc = P[m]
            if np.hypot(Pc[:, 0].mean(), Pc[:, 1].mean()) > OBJ_MAX_M: continue   # background, as on the board
            w = what[m]
            person = (w == PERSON).mean()
            label = 1 if person >= 0.6 else 0
            if 0.25 < person < 0.6: skipped += 1; continue  # a person melted into something else: unclear
            if label == 1:                                   # only a person's MAIN cluster is "a person":
                k = np.bincount(oid[m][w == PERSON]).argmax()  # a lone head or arm is not, nor is it "not a person"
                if np.sum(oid[m] == k) < 0.5 * person_total.get(k, 1): skipped += 1; continue
            img = front_view(Pc, (0.0, 0.0, g))
            if img[0].sum() < 8: skipped += 1; continue      # (almost) nothing inside the picture (e.g. ceiling)
            X.append(img)
            y.append(label)
            info.append((np.hypot(Pc[:, 0].mean(), Pc[:, 1].mean()), len(m), -g))
        if (s + 1) % 200 == 0:
            print(f"  {s + 1}/{n_scenes} scenes, {len(y)} clusters ({int(np.sum(y))} people), {skipped} unclear skipped", flush=True)
    return np.stack(X).astype(np.float16), np.array(y, np.int64), np.array(info, np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="synthetic.npz")
    a = ap.parse_args()
    t0 = time.time()
    X, y, info = make_dataset(a.scenes, a.seed)
    np.savez_compressed(a.out, X=X, y=y, info=info)
    print(f"{len(y)} clusters ({y.sum()} people, {len(y) - y.sum()} other) from {a.scenes} scenes "
          f"in {time.time() - t0:.0f} s -> {a.out}")
