"""Honest metrics for the report: 95% confidence intervals, balanced accuracy, confusion matrices.

    python eval_onnx.py --data data/pvel_test --bundle pi_bundle --save-probs     # once
    python report_metrics.py --probs models/probs_pvel_int8.npy --thr pi_bundle/thresholds_int8.json
    python report_metrics.py --probs models/probs_pvel_fp32.npy --thr models/pvel_thresholds.json

Why: the Phase 1 tables gave single numbers on one test split. A jury will ask "how sure are you?".
  * Wilson 95% CI for every rate (accuracy, recall, false-alarm rate)
  * bootstrap 95% CI for AUC (1,000 resamples)
  * balanced accuracy (the test split is 73% defective, so plain accuracy flatters the model)
  * 2x2 confusion matrix for good-vs-defective and one per defect group (saved as PNG + JSON)
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CLASSES = ["crack", "finger", "black_core", "thick_line", "short_circuit", "dislocation", "other", "DEFECTIVE"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_auc(y, p, n=1000, seed=0):
    if y.min() == y.max():
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--labels", default="models/probs_labels.npy")
    ap.add_argument("--thr", required=True)
    ap.add_argument("--out", default="models")
    a = ap.parse_args()
    P, Y = np.load(a.probs), np.load(a.labels).astype(int)
    thr = json.loads(Path(a.thr).read_text())
    tag = Path(a.probs).stem.replace("probs_", "")
    res, cms = {}, {}
    print(f"=== {tag}: n={len(Y)} | 95% CIs (Wilson for rates, bootstrap for AUC) ===")
    print(f"{'class':14s}{'n':>6s} {'recall [CI]':>22s} {'precision':>10s} {'AUC [CI]':>24s}")
    for k, c in enumerate(CLASSES):
        y, p = Y[:, k], P[:, k]; pred = p >= thr[c]
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
        rl, rh = wilson(tp, tp + fn)
        auc = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
        al, ah = boot_auc(y, p)
        prec = tp / max(tp + fp, 1)
        res[c] = {"n": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                  "recall": tp / max(tp + fn, 1), "recall_ci": [rl, rh], "precision": prec,
                  "auc": auc, "auc_ci": [al, ah]}
        cms[c] = [[tn, fp], [fn, tp]]
        print(f"{c:14s}{tp+fn:6d} {100*tp/max(tp+fn,1):6.1f}% [{100*rl:5.1f},{100*rh:5.1f}]"
              f" {prec:10.3f} {auc:8.3f} [{al:.3f},{ah:.3f}]")
    d = res["DEFECTIVE"]; n = d["tp"] + d["fp"] + d["fn"] + d["tn"]
    acc = (d["tp"] + d["tn"]) / n; tnr = d["tn"] / max(d["tn"] + d["fp"], 1); tpr = d["recall"]
    fal, fah = wilson(d["fp"], d["fp"] + d["tn"]); accl, acch = wilson(d["tp"] + d["tn"], n)
    res["summary"] = {"accuracy": acc, "accuracy_ci": [accl, acch], "balanced_accuracy": (tpr + tnr) / 2,
                      "false_alarm_rate": 1 - tnr, "false_alarm_ci": [fal, fah]}
    print(f"\ngood vs defective: accuracy {100*acc:.1f}% [{100*accl:.1f},{100*acch:.1f}] | "
          f"balanced accuracy {50*(tpr+tnr):.1f}% | false alarms {100*(1-tnr):.1f}% [{100*fal:.1f},{100*fah:.1f}]")
    print("confusion matrix (rows = truth good/defective, cols = predicted good/defective):", cms["DEFECTIVE"])
    # the APP calls a cell defective if the DEFECTIVE head OR any defect-type head fires (pvel_app.health_report)
    T = np.array([thr[c] for c in CLASSES]); app = (P >= T).any(1); yd = Y[:, -1] == 1
    a_fa, a_ms = int((app & ~yd).sum()), int((~app & yd).sum())
    res["app_rule"] = {"accuracy": float((app == yd).mean()), "false_alarms": a_fa, "missed": a_ms,
                       "balanced_accuracy": float(((app & yd).sum() / max(yd.sum(), 1) + (~app & ~yd).sum() / max((~yd).sum(), 1)) / 2)}
    print(f"app decision rule (head OR any type): accuracy {100*res['app_rule']['accuracy']:.1f}% | "
          f"false alarms {a_fa} of {int((~yd).sum())} | missed {a_ms} of {int(yd.sum())}  <- quote THIS for the app")
    Path(a.out).mkdir(exist_ok=True)
    (Path(a.out) / f"metrics_ci_{tag}.json").write_text(json.dumps({"metrics": res, "confusion": cms}, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 4, figsize=(13, 6.4))
        for ax, c in zip(axs.ravel(), CLASSES):
            m = np.array(cms[c]); ax.imshow(m, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, m[i, j], ha="center", va="center",
                            color="white" if m[i, j] > m.max() / 2 else "black", fontsize=12)
            neg = "good" if c == "DEFECTIVE" else f"no {c}"
            ax.set_xticks([0, 1], [neg, c], fontsize=8); ax.set_yticks([0, 1], [neg, c], fontsize=8)
            ax.set_title(c, fontsize=10); ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("truth", fontsize=8)
        fig.suptitle(f"Confusion matrices, {tag}, test split (n={len(Y)})"); fig.tight_layout()
        fig.savefig(Path(a.out) / f"confusion_{tag}.png", dpi=130)
        print("saved", Path(a.out) / f"confusion_{tag}.png")
    except ImportError:
        print("matplotlib not installed: JSON saved, no PNG")


if __name__ == "__main__":
    main()
