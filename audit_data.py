"""Data audit: checks two things that would make the accuracy numbers wrong.

    python audit_data.py --train data/pvel --test data/pvel_test

1. Near-duplicates across splits (leakage). A cell in both train and test inflates test accuracy.
   Uses a 64-bit difference hash (dHash) on the stored 384x384 arrays; Hamming distance <= --max-dist
   counts as a near-duplicate. Prints pairs and saves audit_duplicates.json.
2. Source shortcut. All defect-free cells come from othertypes/good, all defective cells from
   trainval/test. If simple image statistics (brightness percentiles, noise, sharpness, JPEG
   blockiness) can tell the two sources apart, the model could learn the source instead of the defect.
   Test: logistic regression on those statistics, good vs FINGER-ONLY cells (finger defects are tiny,
   so they should not change global statistics). AUC near 0.5 = no shortcut; above about 0.7 = worry.
   (On the 300 bundled cells this gave 0.56.)
"""
import argparse
import json
from pathlib import Path

import numpy as np


def dhash(img):
    import cv2
    s = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (s[:, 1:] > s[:, :-1]).ravel()
    return np.packbits(bits).view(np.uint64)[0]


def popcount64(x):
    x = x.astype(np.uint64)
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def feats(img):
    import cv2
    f = img.astype(np.float32); c = f[96:288, 96:288]
    hp = f - cv2.GaussianBlur(f, (0, 0), 1.5)
    lap = cv2.Laplacian(f, cv2.CV_32F)
    dx = np.abs(np.diff(f, axis=1)); blk = dx[:, 7::8].mean() / (dx.mean() + 1e-6)
    return np.r_[np.percentile(c, [5, 25, 50, 75, 95]), c.std(), hp.std(), np.abs(hp).mean(), lap.var() ** 0.5, blk]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/pvel")
    ap.add_argument("--test", default="data/pvel_test")
    ap.add_argument("--max-dist", type=int, default=4)
    a = ap.parse_args()
    splits = {}
    for name, d in (("train", a.train), ("val", a.train), ("test", a.test)):
        f = Path(d) / f"{name}_x.npy"
        if f.exists():
            splits[name] = (np.load(f, mmap_mode="r"), np.load(Path(d) / f"{name}_y.npy"),
                            (Path(d) / f"{name}_files.txt").read_text(encoding="utf-8").splitlines())
    print("splits:", {k: len(v[1]) for k, v in splits.items()})

    # 1. near-duplicates
    H = {k: np.array([dhash(np.asarray(x)) for x in v[0]], dtype=np.uint64) for k, v in splits.items()}
    report = {}
    for s1, s2 in (("train", "test"), ("val", "test"), ("train", "val")):
        if s1 not in H or s2 not in H:
            continue
        pairs = []
        for j, h in enumerate(H[s2]):
            dist = popcount64(np.bitwise_xor(H[s1], h))
            i = int(dist.argmin())
            if dist[i] <= a.max_dist:
                pairs.append((splits[s1][2][i], splits[s2][2][j], int(dist[i])))
        report[f"{s1}-{s2}"] = pairs
        print(f"{s1} vs {s2}: {len(pairs)} near-duplicate(s) of {len(H[s2])} {s2} images (dHash dist <= {a.max_dist})")
        for p in pairs[:10]:
            print("   ", Path(p[0]).name, "<->", Path(p[1]).name, "dist", p[2])
    Path("audit_duplicates.json").write_text(json.dumps(report, indent=2))

    # 2. source shortcut probe on the test split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, Y, _ = splits["test"]
    good = Y.sum(1) == 0; fin = (Y[:, 1] == 1) & (Y.sum(1) == 1)
    idx = np.where(good | fin)[0]
    rng = np.random.default_rng(0)
    idx = rng.choice(idx, size=min(len(idx), 3000), replace=False)
    F = np.stack([feats(np.asarray(X[i])) for i in idx]); y = (~good[idx]).astype(int)
    if y.min() == y.max():
        print("source probe skipped: test split needs both good and finger-only cells"); return
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), F, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    auc = roc_auc_score(y, p)
    verdict = "no shortcut found" if auc < 0.65 else ("CHECK: possible source shortcut" if auc < 0.8 else "SOURCE SHORTCUT LIKELY")
    print(f"\nsource probe (good vs finger-only, image statistics only, n={len(idx)}): AUC {auc:.3f} -> {verdict}")


if __name__ == "__main__":
    main()
