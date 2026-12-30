"""How good are the defect boxes? Compares el_inspect_v3/locate.py with the labelled PVEL-AD boxes on the test cells.

    python eval_boxes.py            # continues if interrupted; writes models/v2/test_boxes_result.json
AP50 = average precision when a box must overlap the label by IoU >= 0.5 (AP30: 0.3). mAP is the mean over types.
"Located" = of the cells where the app reports the right type: at least one box overlaps a label of that type (IoU >= 0.3).
Box settings were chosen on validation cells.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, "el_inspect_v3")
from locate import boxes  # noqa: E402

C = ["crack", "finger", "black_core", "thick_line", "short_circuit", "dislocation", "other"]


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-12)


def ap(D, G, P, c, t):
    hits, n = [], 0
    for i, ds in enumerate(D):
        g = [b[1:] for b in G[i] if b[0] == c]; n += len(g); used = set()
        for d in ds:
            m = max([(iou(d[1:], b), j) for j, b in enumerate(g) if j not in used], default=(0, 0))
            if m[0] >= t:
                used.add(m[1])
            hits.append((d[0] * P[i, c], m[0] >= t))
    k = np.array([h[1] for h in sorted(hits, key=lambda h: -h[0])], float)
    if not len(k) or not n:
        return 0.0, n
    tp = k.cumsum(); pr, rc = tp / np.arange(1, len(k) + 1), tp / n
    return float(np.sum(np.diff(np.r_[0, rc]) * np.maximum.accumulate(pr[::-1])[::-1])), n


def main():
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--minutes", type=float, default=1e9); a = ap_.parse_args()
    t0 = time.time(); d, out = Path("data/v2b"), Path("models/v2"); part = out / "test_boxes_pred.json"
    X = np.load(d / "test_x.npy", mmap_mode="r"); G = json.loads((d / "test_boxes.json").read_text()); n = len(X)
    S = json.loads(part.read_text()) if part.exists() else []
    s = ort.InferenceSession("el_inspect_v3/pvel_v2_fp32.onnx", providers=["CPUExecutionProvider"])
    while len(S) < n:
        x = ((np.array(X[len(S)]).astype(np.float32) / 255 - .449) / .226)[None, None]
        z, h = s.run(None, {"image": x})
        S.append({"p": (1 / (1 + np.exp(-z[0].astype(float)))).tolist(), "b": [boxes(h[0, c], k) for c, k in enumerate(C)]})
        if (time.time() - t0) / 60 > a.minutes:
            part.write_text(json.dumps(S)); print(f"{len(S)}/{n}, run again to continue"); return
    part.write_text(json.dumps(S))
    P = np.array([q["p"] for q in S]); thr = json.loads(Path("el_inspect_v3/thresholds.json").read_text())
    strict = np.load(d / "test_strict.npy"); res = {}
    for title, sel in (("all test cells", np.arange(n)), ("no same-grain neighbour in training", np.where(strict)[0])):
        g, p, r = [G[i] for i in sel], P[sel], {}
        print(f"\n=== {title} (n={len(sel)}) ===\n{'type':14s}{'labels':>8s}{'AP50':>8s}{'AP30':>8s}   located")
        for c, k in enumerate(C):
            D = [S[i]["b"][c] for i in sel]; a5, m = ap(D, g, p, c, .5); a3, _ = ap(D, g, p, c, .3)
            q = [i for i in range(len(sel)) if p[i, c] >= thr[k] and any(b[0] == c for b in g[i])]
            ok = sum(any(iou(b[1:], w[1:]) >= .3 for b in D[i] for w in g[i] if w[0] == c) for i in q)
            r[k] = {"labels": m, "AP50": round(a5, 3), "AP30": round(a3, 3), "located": [ok, len(q)]}
            print(f"{k:14s}{m:8d}{a5:8.3f}{a3:8.3f}   {ok}/{len(q)}")
        r["mAP50"], r["mAP30"] = (round(float(np.mean([r[k][m] for k in C])), 3) for m in ("AP50", "AP30"))
        print(f"mean over the 7 types: mAP50 {r['mAP50']}, mAP30 {r['mAP30']}"); res[title] = r
    (out / "test_boxes_result.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
