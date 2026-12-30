"""Phase 2 data set: sharper images, more cracked cells, no leakage.   (nothing is deleted or overwritten)

    python prep_v2.py            # about 30-60 minutes, needs about 9 GB free disk and 6 GB free RAM
    python prep_v2.py --check    # quick trial on a small sample

What changes from Phase 1 (data/pvel):
  * 640x640 instead of 384x384: small cracks were lost when shrinking
  * labelled cells of the official test folder that our test split does NOT use may be used for training
    -> this is our own split, so results are not comparable with papers that use the official PVEL-AD split
  * the TEST cells stay the same as in Phase 1 (without the copies), so old and new models can be compared
  * copies of test cells are never used. Cells that only share the crystal grain with a test cell (most likely the
    neighbouring wafer of the same silicon block: a different cell with its own defects) stay out of val, and out of
    train too unless they show a rare defect (crack, thick line, dislocation, other)
  * test_strict.npy marks the test cells with no such neighbour in train: train_v2.py --test reports both results
  * no train cell is a copy of, or shares the grain with, a val cell
  Limits: near-blank cells and the grain of mostly dark cells cannot be compared (copies of dark cells are caught)
Output data/v2b: {train,val,test}_x.npy (uint8), _y.npy, _boxes.json (0..1 coordinates), _files.txt, report.json
"""
import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["crack", "finger", "black_core", "thick_line", "short_circuit", "dislocation", "other"]
GROUPS = {"crack": "crack", "star_crack": "crack", "finger": "finger", "black_core": "black_core",
          "thick_line": "thick_line", "short_circuit": "short_circuit", "horizontal_dislocation": "dislocation",
          "vertical_dislocation": "dislocation", "corner": "other", "fragment": "other", "scratch": "other",
          "printing_error": "other"}
GRAIN, GRAIN_DISLOCATION, COPY = 0.30, 0.80, 2.0          # same-grain score (dislocation cells all share bright
# stripes, so they need a much higher score); copy = mean pixel difference (of 255) at 64x64


def name_of(line):
    return line.replace("\\", "/").split("/")[-1].strip()


def read_xml(p):
    r = ET.parse(p).getroot(); s = r.find("size")
    w, h = float(s.findtext("width") or 1024), float(s.findtext("height") or 1024)
    out = []
    for o in r.findall("object"):
        g = GROUPS.get((o.findtext("name") or "").strip()); b = o.find("bndbox")
        if g and b is not None:
            x = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            out.append([CLASSES.index(g), x[0] / w, x[1] / h, x[2] / w, x[3] / h])
    return out


def imread(p):
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise RuntimeError(f"cannot read {p}")
    return im


class Grain:
    """crystal-grain fingerprint of a cell (same idea as confirm_twins.py, at half the size)"""

    def __init__(self, mean384):
        row = mean384[:, 40:-40].mean(1)
        bar = cv2.dilate((row < 0.85 * np.median(row[40:-40])).astype(np.uint8)[:, None], np.ones((25, 1), np.uint8)).ravel()
        k = np.ones((384, 384), np.float32); k[bar > 0] = 0
        k[:30] = k[-30:] = 0; k[:, :30] = k[:, -30:] = 0
        self.keep = k

    def __call__(self, im384):
        f = im384.astype(np.float32); keep = self.keep
        a = (cv2.GaussianBlur(f, (0, 0), 2) - cv2.GaussianBlur(f, (0, 0), 8)) * keep
        a -= a.sum(1, keepdims=True) / np.maximum(keep.sum(1, keepdims=True), 1); a *= keep
        s = a.std() + 1e-3; a = np.clip(a, -4 * s, 4 * s) * keep
        fine = np.clip(cv2.resize(a, (192, 192), interpolation=cv2.INTER_AREA) / s * 40, -127, 127).astype(np.int8)
        c = (cv2.GaussianBlur(f, (0, 0), 3) - cv2.GaussianBlur(f, (0, 0), 12)) * keep
        s = c.std() + 1e-6
        coarse = cv2.resize(np.clip(c, -3 * s, 3 * s) / s, (64, 64), interpolation=cv2.INTER_AREA)
        return fine, coarse.astype(np.float16), cv2.resize(im384, (64, 64), interpolation=cv2.INTER_AREA)


def score(a, b):
    return float(cv2.matchTemplate(a.astype(np.float32), b.astype(np.float32)[6:-6, 12:-12], cv2.TM_CCOEFF_NORMED).max())


def norm(V):
    V = V.reshape(len(V), -1).astype(np.float32); V -= V.mean(1, keepdims=True)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6)


def matches(F, ref, pool, label):
    """-> (same grain, copy): which pool cells match any ref cell"""
    fine, coarse, small, dark, blank, limit = F
    ref, pool = np.asarray(ref), np.asarray(pool)
    out, copies = np.zeros(len(pool), bool), np.zeros(len(pool), bool)
    rt, rc = ref[~dark[ref] & ~blank[ref]], ref[~blank[ref]]
    R = np.stack([norm(np.roll(coarse[rt], (dy, dx), (1, 2))) for dy in (-1, 0, 1) for dx in range(-4, 5)]) if len(rt) else None
    S = small[rc].reshape(len(rc), -1).astype(np.float32); s2 = (S * S).sum(1)
    t0 = time.time()
    for a in range(0, len(pool), 256):
        p = pool[a:a + 256]
        e = small[p].reshape(len(p), -1).astype(np.float32)
        j = ((e * e).sum(1)[:, None] + s2 - 2 * e @ S.T).argmin(1)
        cp = (np.abs(S[j] - e).mean(1) < COPY) & ~blank[p]
        copies[a:a + 256] = cp; hit = np.zeros(len(p), bool)
        tx = np.where(~dark[p] & ~blank[p] & ~cp)[0]
        if len(tx) and R is not None:
            q = norm(coarse[p[tx]]).T; best = np.full((len(tx), len(rt)), -1, np.float32)
            for r in R:
                np.maximum(best, (r @ q).T, out=best)
            k = min(4, len(rt)); top = np.argpartition(-best, k - 1, axis=1)[:, :k]
            with ThreadPoolExecutor() as ex:
                res = ex.map(lambda z: max(score(fine[p[tx[z]]], fine[rt[c]]) for c in top[z]), range(len(tx)))
            hit[tx] = np.array(list(res)) >= limit[p[tx]]
        out[a:a + 256] = hit
        if (a // 256) % 20 == 0:
            print(f"   {label}: {min(a+256, len(pool))}/{len(pool)}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    print(f"{label}: {int(out.sum())} of {len(pool)} share a grain, {int(copies.sum())} copies", flush=True)
    return out, copies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\pvelad\solar_cell_EL_image\PVELAD\EL2021")
    ap.add_argument("--test-ann", default=r"C:\pvelad\test_ann")
    ap.add_argument("--old-test", default="data/pvel_test")
    ap.add_argument("--twins", default="confirm_twins.json", help="only used to report the Phase 1 grain groups")
    ap.add_argument("--out", default="data/v2b")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--max-finger", type=int, default=1700, help="cells whose only defect is a finger")
    ap.add_argument("--max-core", type=int, default=700, help="cells whose only defect is a black core (same limit for short circuit)")
    ap.add_argument("--good", type=int, default=3000)
    ap.add_argument("--val", type=int, default=1400)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out + ("_check" if a.check else ""))
    if (out / "report.json").exists() and not a.check:
        sys.exit(f"{out} already exists. Nothing was changed. Use --out data/v2c for another version.")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    tann = {p.stem: p for p in Path(a.test_ann).rglob("*.xml")}
    items = []                                       # (path, boxes, source)
    for p in sorted((root / "trainval" / "JPEGImages").glob("*.jpg")):
        x = root / "trainval" / "Annotations" / (p.stem + ".xml")
        b = read_xml(x) if x.exists() else []
        if b:
            items.append((p, b, "trainval"))
    for p in sorted((root / "test" / "JPEGImages").glob("*.jpg")):
        b = read_xml(tann[p.stem]) if p.stem in tann else []
        if b:
            items.append((p, b, "test"))
    items += [(p, [], "good") for p in sorted((root / "othertypes" / "good").glob("*.jpg"))]
    old_test = {name_of(l) for l in (Path(a.old_test) / "test_files.txt").read_text(encoding="utf-8").splitlines()}
    if a.check:
        keep = [i for i, it in enumerate(items) if it[0].name in old_test]
        rest = [i for i, it in enumerate(items) if it[0].name not in old_test]
        sel = np.r_[rng.choice(keep, 250, replace=False), rng.choice(rest, 650, replace=False)]
        items = [items[i] for i in sorted(sel)]; a.val = 100
    N = len(items); Y = np.zeros((N, 7), np.uint8)
    for i, (_, b, _) in enumerate(items):
        for x in b:
            Y[i, x[0]] = 1
    is_test = np.array([it[0].name in old_test for it in items])
    print(f"cells: {N} labelled ({dict(zip(*np.unique([it[2] for it in items], return_counts=True)))}), "
          f"Phase 1 test cells found: {int(is_test.sum())}", flush=True)

    # 1. fingerprints of every cell
    s = [imread(items[i][0]) for i in rng.choice(np.where(Y.sum(1) == 0)[0], min(300, int((Y.sum(1) == 0).sum())), replace=False)]
    g = Grain(np.mean([cv2.resize(x, (384, 384), interpolation=cv2.INTER_AREA).astype(np.float32) for x in s], 0)); del s
    fine, coarse = np.zeros((N, 192, 192), np.int8), np.zeros((N, 64, 64), np.float16)
    small, dark, blank = np.zeros((N, 64, 64), np.uint8), np.zeros(N, bool), np.zeros(N, bool)

    def one(i):
        im = cv2.resize(imread(items[i][0]), (384, 384), interpolation=cv2.INTER_AREA)
        fine[i], coarse[i], small[i] = g(im)
        dark[i], blank[i] = (im < 30).mean() > 0.35, im.std() < 12
    t0 = time.time()
    with ThreadPoolExecutor() as ex:
        for n, _ in enumerate(ex.map(one, range(N))):
            if (n + 1) % 4000 == 0:
                print(f"   fingerprints {n+1}/{N}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    F = (fine, coarse, small, dark, blank, np.where(Y[:, 5] == 1, GRAIN_DISLOCATION, GRAIN))

    # 2. leak-free split
    te, pool = np.where(is_test)[0], np.where(~is_test)[0]
    grain, copy = matches(F, te, pool, "pool vs test")
    rare = Y[:, [0, 3, 5, 6]].any(1); good = Y.sum(1) == 0
    clean = pool[~grain & ~copy]; pool = pool[~copy & (~grain | rare[pool])]
    cd, cg = clean[~good[clean]], clean[good[clean]]
    nv = min(a.val, len(clean) // 4)
    # val: at random, plus extra cells of the rare defects so that their thresholds can be tuned
    va = np.r_[rng.choice(cd, int(nv * .6), replace=False), rng.choice(cg, min(int(nv * .3), len(cg) // 3), replace=False)]
    for c, k in ((0, 90), (3, 60), (5, 40)):
        q = np.setdiff1d((clean if c != 5 else pool)[Y[clean if c != 5 else pool, c] == 1], va)
        va = np.r_[va, rng.choice(q, min(k if not a.check else 5, len(q) // 3), replace=False)]
    rest = np.setdiff1d(pool, va); grain, copy = matches(F, va, rest, "train candidates vs val"); rest = rest[~grain & ~copy]
    only = lambda c: rest[(Y[rest].sum(1) == 1) & (Y[rest, CLASSES.index(c)] == 1)]
    drop = []
    for ids, cap in ((only("finger"), a.max_finger), (only("black_core"), a.max_core), (only("short_circuit"), a.max_core),
                     (rest[good[rest]], a.good)):
        if len(ids) > cap:
            drop.append(rng.choice(ids, len(ids) - cap, replace=False))
    tr = np.setdiff1d(rest, np.concatenate(drop)) if drop else rest
    # copies between test and the Phase 1 training data are left out of the test set
    phase1 = {name_of(l) for f in ("train", "val") for l in (Path("data/pvel") / f"{f}_files.txt").read_text(encoding="utf-8").splitlines()} \
        if Path("data/pvel/train_files.txt").exists() else set()
    p1 = np.array([i for i in range(N) if items[i][0].name in phase1], int)
    if len(p1):
        S = small[p1].reshape(len(p1), -1).astype(np.float32); s2 = (S * S).sum(1); keep = []
        for i in te:
            e = small[i].ravel().astype(np.float32); j = (s2 - 2 * S @ e).argmin()
            keep.append(blank[i] or np.abs(S[j] - e).mean() >= COPY)
        print(f"test: {len(te) - int(np.sum(keep))} copies of Phase 1 training cells left out"); te = te[np.array(keep)]
    grain, copy = matches(F, tr, te, "test vs final train")
    if copy.any():
        print(f"test: {int(copy.sum())} more copies left out"); te, grain, copy = te[~copy], grain[~copy], copy[~copy]
    np.save(out / "test_strict.npy", ~grain)
    print(f"test: {int((~grain).sum())} of {len(te)} cells have no same-grain neighbour in train", flush=True)

    # 3. write
    rep = {"size": a.size, "classes": CLASSES, "test_strict": int((~grain & ~copy).sum()), "note": "own split; test = Phase 1 test cells without copies"}
    for name, ids in (("train", rng.permutation(tr)), ("val", va), ("test", te)):
        X = np.lib.format.open_memmap(out / f"{name}_x.npy", mode="w+", dtype=np.uint8, shape=(len(ids), a.size, a.size))

        def put(k):
            X[k] = cv2.resize(imread(items[ids[k]][0]), (a.size, a.size), interpolation=cv2.INTER_AREA)
        with ThreadPoolExecutor() as ex:
            list(ex.map(put, range(len(ids))))
        X.flush(); del X
        np.save(out / f"{name}_y.npy", Y[ids])
        (out / f"{name}_boxes.json").write_text(json.dumps([items[i][1] for i in ids]))
        (out / f"{name}_files.txt").write_text("\n".join(str(items[i][0]) for i in ids), encoding="utf-8")
        rep[name] = {"n": len(ids), "good": int(good[ids].sum()), **{c: int(Y[ids, k].sum()) for k, c in enumerate(CLASSES)}}
        print(f"{name}: {rep[name]}", flush=True)
    (out / "classes.json").write_text(json.dumps(CLASSES)); (out / "report.json").write_text(json.dumps(rep, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    main()
