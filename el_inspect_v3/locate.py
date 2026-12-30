"""Defect boxes from the 40x40 defect map that the Phase 2 model was trained to draw (numpy only).

The model returns one map per defect type. Every connected spot above that type's level becomes one box; its score is
the strongest point of the spot. Levels and edge trims were chosen on validation cells (LEVEL, TRIM below).
"""
import numpy as np

UP = 4                                                         # the map is enlarged 4 times before boxes are read
LEVEL = {"crack": .6, "finger": .6, "black_core": .7, "thick_line": .6, "short_circuit": .2, "dislocation": .4, "other": .8}
TRIM = {"crack": .5, "finger": .5, "black_core": .25, "thick_line": .5, "short_circuit": .25, "dislocation": .75, "other": .75}
FINGER_WIDTH = 0.015625                                        # median labelled width, as a share of the cell


def enlarge(h):
    n = h.shape[0]; t = np.clip((np.arange(n * UP) + .5) / UP - .5, 0, n - 1)
    a = t.astype(int); b = np.minimum(a + 1, n - 1); w = t - a
    r = h[a] * (1 - w)[:, None] + h[b] * w[:, None]
    return r[:, a] * (1 - w) + r[:, b] * w


def spots(m):
    """connected regions (8 neighbours) of a boolean map -> list of (row indices, column indices)"""
    parent, runs, prev = [], [], []

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for y in np.where(m.any(1))[0]:
        e = np.flatnonzero(np.diff(np.r_[0, m[y].astype(np.int8), 0])); now = []
        for x0, x1 in zip(e[::2], e[1::2]):
            i = len(parent); parent.append(i); runs.append((y, x0, x1)); now.append((y, x0, x1, i))
            for py, p0, p1, j in prev:
                if py == y - 1 and p0 <= x1 and x0 <= p1:
                    a, b = root(i), root(j); parent[max(a, b)] = min(a, b)
        prev = now
    groups = {}
    for i, (y, x0, x1) in enumerate(runs):
        groups.setdefault(root(i), []).append((y, x0, x1))
    return [(np.concatenate([np.full(b - a, y) for y, a, b in g]), np.concatenate([np.arange(a, b) for y, a, b in g]))
            for g in groups.values()]


def boxes(logit_map, key):
    """one 40x40 map -> [(score, x0, y0, x1, y1), ...], strongest first, coordinates 0..1"""
    p = 1 / (1 + np.exp(-np.asarray(logit_map, np.float32)))
    if p.max() < LEVEL[key]:
        return []
    q = enlarge(p); S, out, n = q.shape[0], [], p.shape[0]
    for r, c in spots(q >= LEVEL[key]):
        w = q[r, c]; x0, y0, x1, y1 = c.min() / S, r.min() / S, (c.max() + 1) / S, (r.max() + 1) / S
        dx, dy = min(TRIM[key] / n, (x1 - x0) * .35), min(TRIM[key] / n, (y1 - y0) * .35)
        if key == "finger":
            dx = 0
            if x1 - x0 < 4.5 / n:                              # one finger: thinner than a map step, use its usual width
                m = float(((c + .5) * w).sum() / w.sum() / S); x0, x1 = m - FINGER_WIDTH / 2, m + FINGER_WIDTH / 2
        out.append((float(w.max()), float(x0 + dx), float(y0 + dy), float(x1 - dx), float(y1 - dy)))
    return sorted(out, reverse=True)


def region_name(b, size):
    """'upper left', 'centre' ... from the box centre"""
    x, y = (b[0] + b[2]) / 2 / size, (b[1] + b[3]) / 2 / size
    v = "upper" if y < 1 / 3 else "lower" if y > 2 / 3 else ""
    h = "left" if x < 1 / 3 else "right" if x > 2 / 3 else ""
    return (v + " " + h).strip() or "centre"
