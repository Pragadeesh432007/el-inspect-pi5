"""Test the new ONNX models on the test cells and compare them with the Phase 1 models on the SAME cells.

    python eval_v2.py              # original files, then simulated camera photos; continues if interrupted
Needs pi_v2 (export_v2.py) and data/v2b (prep_v2.py). Writes models/v2/test_*.npy and models/v2/test_results.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["crack", "finger", "black_core", "thick_line", "short_circuit", "dislocation", "other", "DEFECTIVE"]


def photo(im, r):
    """same simulated camera photo as train_v2.py"""
    s = im.shape[0]
    M = cv2.getRotationMatrix2D((s / 2, s / 2), r.uniform(-4, 4), r.uniform(.93, 1.10))
    M[:, 2] += r.uniform(-.03, .03, 2) * s
    f = cv2.warpAffine(im, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=int(r.integers(5, 40))).astype(np.float32)
    f = 255 * (f / 255) ** r.uniform(.75, 1.3) * r.uniform(.65, 1.1) + r.uniform(0, 30)
    t = r.uniform(0, 2 * np.pi); x = np.linspace(-1, 1, s, dtype=np.float32)
    f *= 1 + r.uniform(0, .25) * (np.cos(t) * x[None] + np.sin(t) * x[:, None])
    if r.random() < .4:
        f = cv2.GaussianBlur(f, (0, 0), r.uniform(.4, 1.1))
    return f


def ci(k, n, z=1.96):
    if not n:
        return "-"
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100*p:.1f}% ({100*(c-h):.1f}-{100*(c+h):.1f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2b"); ap.add_argument("--models", default="pi_v2"); ap.add_argument("--out", default="models/v2")
    ap.add_argument("--minutes", type=float, default=1e9, help="stop after this time; run again to continue")
    a = ap.parse_args(); t0 = time.time(); d, m, out = Path(a.data), Path(a.models), Path(a.out)
    X = np.load(d / "test_x.npy", mmap_mode="r"); Y7 = np.load(d / "test_y.npy")
    Y = np.concatenate([Y7, Y7.sum(1, keepdims=True) > 0], 1).astype(int); n = len(Y)
    for mode in ("file", "photo"):
        for v in ("fp32", "int8"):
            f = out / f"test_{mode}_{v}.npy"; P = np.load(f) if f.exists() else np.full((n, 8), np.nan, np.float32)
            o = ort.SessionOptions(); s = ort.InferenceSession(str(m / f"pvel_v2_{v}.onnx"), o, providers=["CPUExecutionProvider"])
            for i in np.where(np.isnan(P[:, 0]))[0]:
                im = np.array(X[i]); im = photo(im, np.random.default_rng(1000 + i)) if mode == "photo" else im.astype(np.float32)
                x = ((np.clip(im, 0, 255) / 255 - .449) / .226).astype(np.float32)[None, None]
                P[i] = 1 / (1 + np.exp(-s.run(["logits"], {"image": x})[0][0]))
                if (time.time() - t0) / 60 > a.minutes:
                    np.save(f, P); print(f"{mode} {v}: {int((~np.isnan(P[:, 0])).sum())}/{n}, run again to continue"); return
            np.save(f, P)
    # ---- tables
    thr = {v: np.array([json.loads((m / f"thresholds_v2_{v}.json").read_text())[c] for c in CLASSES]) for v in ("fp32", "int8")}
    L = np.array([max([np.hypot(b[3] - b[1], b[4] - b[2]) * 1024 for b in q if b[0] == 0], default=0) for q in json.loads((d / "test_boxes.json").read_text())])
    sets = {"new FP32": (np.load(out / "test_file_fp32.npy"), thr["fp32"]), "new INT8": (np.load(out / "test_file_int8.npy"), thr["int8"]),
            "new FP32, photo": (np.load(out / "test_photo_fp32.npy"), thr["fp32"]), "new INT8, photo": (np.load(out / "test_photo_int8.npy"), thr["int8"])}
    nm = lambda f: [l.replace("\\", "/").split("/")[-1] for l in Path(f).read_text(encoding="utf-8").splitlines()]
    try:
        pos = {x: i for i, x in enumerate(nm("data/pvel_test/test_files.txt"))}; k = [pos[x] for x in nm(d / "test_files.txt")]
        sets = {**{f"Phase 1 {v.upper()}": (np.load(f"models/probs_pvel_{v}.npy")[k], np.array([json.loads(Path(t).read_text())[c] for c in CLASSES]))
                   for v, t in (("fp32", "models/pvel_thresholds.json"), ("int8", "pi_bundle/thresholds_int8.json"))}, **sets}
    except (FileNotFoundError, KeyError) as e:
        print("Phase 1 scores not available:", e)
    strict = np.load(d / "test_strict.npy"); g = Y[:, 7] == 0; res = {}
    for title, sel in (("ALL TEST CELLS", np.ones(n, bool)), ("ONLY CELLS WITH NO SAME-GRAIN NEIGHBOUR IN TRAINING", strict)):
        print(f"\n===== {title}: {int(sel.sum())} ({int((g & sel).sum())} good) =====")
        for name, (P, t) in sets.items():
            H = P >= t; q = H[:, 7]; e = H.any(1); r = {}
            for lab, z in (("output", q), ("app rule", e)):
                fa, ms = int((z & g & sel).sum()), int((~z & ~g & sel).sum()); G, D = int((g & sel).sum()), int((~g & sel).sum())
                r[lab] = {"accuracy": ci(G + D - fa - ms, G + D), "balanced": round(50 * ((G - fa) / G + (D - ms) / D), 1), "false_alarms": [fa, G], "missed": [ms, D]}
            for c in range(7):
                y = (Y[:, c] == 1) & sel; tp = int((H[:, c] & y).sum()); pr = int((H[:, c] & sel).sum())
                r[CLASSES[c]] = {"recall": ci(tp, int(y.sum())), "precision": round(tp / max(pr, 1), 3), "F1": round(2 * tp / max(pr + int(y.sum()), 1), 3)}
            r["cracks_by_length"] = {f"{u}-{w}": f"{int((H[:, 0] & (L >= u) & (L < w) & sel).sum())}/{int(((L >= u) & (L < w) & sel).sum())}"
                                     for u, w in ((1, 60), (60, 100), (100, 150), (150, 250), (250, 2000))}
            res.setdefault(title, {})[name] = r
            print(f"{name:16s} acc {r['output']['accuracy']} bal {r['output']['balanced']} FA {r['output']['false_alarms']} miss {r['output']['missed']} | app {r['app rule']['accuracy']}"
                  f" FA {r['app rule']['false_alarms'][0]} miss {r['app rule']['missed'][0]}\n{'':17s}crack recall {r['crack']['recall']} prec {r['crack']['precision']} | F1 " +
                  " ".join(f"{c}:{r[c]['F1']}" for c in CLASSES[:6]) + f"\n{'':17s}cracks by length {r['cracks_by_length']}")
    (out / "test_results.json").write_text(json.dumps(res, indent=2)); print("saved", out / "test_results.json")


if __name__ == "__main__":
    main()
