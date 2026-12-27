"""Overlap between the test split and train/val: true image copies, and cells with the same crystal grain.

    python confirm_twins.py --train data/pvel --test data/pvel_test      # needs eval_onnx.py --save-probs first

  COPY        nearly the same image (mean pixel difference < 2 of 255 at 128x128). This is leakage.
  SAME GRAIN  the crystal grain pattern matches (score >= 0.3; random pairs score about 0.07) but finger lines,
              smudges and often the labels differ. Most likely different cells cut from neighbouring wafers of
              one silicon block. Not a copy, but not fully independent either.
Prints accuracy with and without each group. Mostly dark cells (black core) have no visible grain, so only
copies are counted for them; near-blank cells (short circuit) cannot be judged at all.
Saves confirm_twins.json and twins_check.png.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def small(x):
    return cv2.resize(np.asarray(x), (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def norm(V):
    V = V - V.mean(1, keepdims=True)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/pvel")
    ap.add_argument("--test", default="data/pvel_test")
    a = ap.parse_args()
    parts = [np.load(Path(a.train) / f"{s}_x.npy", mmap_mode="r") for s in ("train", "val")]
    ty = np.concatenate([np.load(Path(a.train) / f"{s}_y.npy") for s in ("train", "val")])
    n0 = len(parts[0])
    tr = lambda j: np.asarray(parts[0][j] if j < n0 else parts[1][j - n0])
    te = np.load(Path(a.test) / "test_x.npy", mmap_mode="r"); ey = np.load(Path(a.test) / "test_y.npy")
    print("reading images ...", flush=True)
    S = np.stack([small(tr(j)) for j in range(len(ty))]); E = np.stack([small(x) for x in te])
    mean = S.mean(0); sb, eb = S.std(1) < 12, E.std(1) < 12
    V, W = norm(S - mean), norm(E - mean); V[sb] = 0; W[eb] = 0
    nn, nj = np.empty(len(W)), np.empty(len(W), int)
    for s in range(0, len(W), 500):
        c = W[s:s + 500] @ V.T; nn[s:s + 500] = c.max(1); nj[s:s + 500] = c.argmax(1)

    rng = np.random.default_rng(0)
    pick = rng.choice(len(ty), min(500, len(ty)), replace=False)
    m384 = np.mean([tr(j).astype(np.float32) for j in pick], axis=0)

    # ignore what every cell shares: outer rim, busbars and solder marks (rows where the average cell is dark/edgy)
    row = m384[:, 40:-40].mean(1)
    bar = cv2.dilate((row < 0.85 * np.median(row[40:-40])).astype(np.uint8)[:, None], np.ones((25, 1), np.uint8)).ravel()
    keep = np.ones((384, 384), np.float32); keep[bar > 0] = 0
    keep[:30] = keep[-30:] = 0; keep[:, :30] = keep[:, -30:] = 0
    print(f"area used for texture: {100*keep.mean():.0f}% of the cell")

    def fine(x):
        f = x.astype(np.float32)
        f = cv2.GaussianBlur(f, (0, 0), 2.0) - cv2.GaussianBlur(f, (0, 0), 8.0)
        f = f * keep
        f = f - f.sum(1, keepdims=True) / np.maximum(keep.sum(1, keepdims=True), 1)     # grid lines
        s = np.sqrt((f * keep).std()**2 + 1e-6)
        return np.clip(f, -4 * s, 4 * s) * keep                                         # no single edge dominates

    def score(j, i):
        """best normalised correlation of fine texture over shifts up to 24 px"""
        A, B = fine(tr(j)), fine(np.asarray(te[i]))
        return float(cv2.matchTemplate(A, B[12:-12, 24:-24], cv2.TM_CCOEFF_NORMED).max())

    # mostly-dark cells (black core) share the same dark centre / bright rim, so texture cannot identify them
    dark = lambda x: float((np.asarray(x) < 30).mean()) > 0.35
    ed = np.array([dark(x) for x in te]); td = np.array([dark(tr(j)) for j in range(len(ty))])
    ok = np.where(~eb & ~ed)[0]; okt = np.where(~sb & ~td)[0]
    ref = np.array([score(int(rng.choice(okt)), int(rng.choice(ok))) for _ in range(2000)])
    thr = 0.3
    print(f"reference, 2000 random textured pairs: fine-texture score median {np.median(ref):.3f}, "
          f"99th {np.percentile(ref, 99):.3f}, max {ref.max():.3f} -> same grain if >= {thr:.2f}")

    # textured cells: test the 5 most similar train/val cells by texture; dark cells: only near-exact copies count
    twin = np.zeros(len(te), bool); best, bj = np.full(len(te), -1.0), nj.copy()
    mad, cj, s2 = np.empty(len(te)), np.empty(len(te), int), (S * S).sum(1)
    for q0 in range(0, len(te), 250):                     # nearest train/val image by raw pixels
        e = E[q0:q0 + 250]; c = ((e * e).sum(1)[:, None] + s2 - 2 * e @ S.T).argmin(1)
        cj[q0:q0 + 250] = c; mad[q0:q0 + 250] = np.abs(S[c] - e).mean(1)
    copy = (mad < 2.0) & ~eb
    # search: coarse texture at 64x64 against EVERY textured train/val cell, allowing shifts, then fine check of the top 5
    def coarse(x):
        f = x.astype(np.float32)
        f = (cv2.GaussianBlur(f, (0, 0), 3) - cv2.GaussianBlur(f, (0, 0), 12)) * keep
        s_ = f.std() + 1e-6
        return cv2.resize(np.clip(f, -3 * s_, 3 * s_), (64, 64), interpolation=cv2.INTER_AREA)
    print("searching (the slow part) ...", flush=True)
    CT = norm(np.stack([coarse(tr(int(j))) for j in okt]).reshape(len(okt), -1))
    CE = np.stack([coarse(np.asarray(te[int(i)])) for i in ok])
    top = np.empty((len(ok), 5), int)
    for s in range(0, len(ok), 250):
        bestc = np.full((len(CE[s:s + 250]), len(okt)), -1, np.float32)
        for dy in (-1, 0, 1):
            for dx in range(-4, 5):
                q = norm(np.roll(CE[s:s + 250], (dy, dx), (1, 2)).reshape(len(bestc), -1))
                np.maximum(bestc, q @ CT.T, out=bestc)
        k = min(5, len(okt)); top[s:s + 250, :k] = okt[np.argpartition(-bestc, k - 1, axis=1)[:, :k]]
        print(f"   searched {min(s+250, len(ok))}/{len(ok)}", flush=True)
    for n, i in enumerate(ok):
        for j in top[n]:
            q = score(int(j), int(i))
            if q > best[i]:
                best[i], bj[i] = q, j
    twin[ok] = best[ok] >= thr
    twin |= copy
    print(f"\nCOPIES: {int(copy.sum())} of {len(te)} test cells")
    print(f"SAME GRAIN or copy: {int(twin.sum())} of {len(te)} | not judged: {int(eb.sum())} near-blank cells")
    h = np.histogram(best[ok], bins=[-1, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.01])[0]
    print("   best grain score, textured cells, bins <.1 .. >.9:", h.tolist())

    good = ey.sum(1) == 0; out = {"threshold": thr, "ref_max": float(ref.max()), "n_copy": int(copy.sum()), "copy_test_idx": np.where(copy)[0].tolist(), "n_same_grain_or_copy": int(twin.sum()),
        "pairs": [[int(i), int(bj[i]), round(float(best[i]), 3)] for i in range(len(te))],   # test idx, train+val idx, score
        "twin_test_idx": np.where(twin)[0].tolist(), "hist": h.tolist(), "models": {}}
    for m, tf in (("int8", "pi_bundle/thresholds_int8.json"), ("fp32", "models/pvel_thresholds.json")):
        f = Path(f"models/probs_pvel_{m}.npy")
        if not f.exists():
            continue
        P = np.load(f); T = json.loads(Path(tf).read_text()); pred = P[:, 7] >= T["DEFECTIVE"]; cr = P[:, 0] >= T["crack"]
        out["models"][m] = {}
        for name, k in (("all", np.ones(len(te), bool)), ("no copies", ~copy), ("same grain", twin), ("no match", ~twin)):
            fa, ng = int((pred & good & k).sum()), int((good & k).sum())
            ms, nd = int((~pred & ~good & k).sum()), int((~good & k).sum())
            c = (ey[:, 0] == 1) & k; r = [int((cr & c).sum()), int(c.sum())]
            acc = 1 - (fa + ms) / max(ng + nd, 1)
            out["models"][m][name] = {"accuracy": acc, "false_alarms": [fa, ng], "missed": [ms, nd], "crack_found": r}
            print(f"{m} {name:10s} n={ng+nd:5d} accuracy {100*acc:5.1f}%  false alarms {fa}/{ng}  missed {ms}/{nd}  cracks found {r[0]}/{r[1]}")
    Path("confirm_twins.json").write_text(json.dumps(out))

    # picture: weakest confirmed textured, strongest rejected textured, confirmed dark, rejected dark
    tx = np.where(twin & ~ed)[0]; rj = np.where(~twin & ~ed & ~eb)[0]
    rows = []
    for idx, jj in ((tx[np.argsort(best[tx])][:4], bj), (rj[np.argsort(-best[rj])][:4], bj),
                    (np.where(copy)[0][:4], cj)):
        tiles = [np.hstack([cv2.resize(tr(jj[i]), (220, 220)), np.full((220, 4), 255, np.uint8),
                            cv2.resize(np.asarray(te[i]), (220, 220))]) for i in idx]
        tiles += [np.zeros((220, 444), np.uint8)] * (4 - len(tiles))
        rows.append(np.hstack([np.pad(t, 5, constant_values=128) for t in tiles]))
    cv2.imwrite("twins_check.png", np.vstack(rows))
    print("\nsaved confirm_twins.json and twins_check.png (rows: weakest same-grain matches | strongest rejected | copies)")


if __name__ == "__main__":
    main()
