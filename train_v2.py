"""Phase 2 training: 640 px, learns WHERE each defect is, trained with camera effects.  Needs data/v2b (prep_v2.py).

    python train_v2.py --speed          # 1 minute: how long would training take on this computer?
    python train_v2.py                  # train; run the SAME command again to continue after an interruption
    python train_v2.py --test           # once, at the very end: result on the test cells

Differences from Phase 1 (train_pvel.py)
  * 640 px input, so small cracks stay visible
  * a second output, a 40x40 defect map, is trained on the labelled boxes; the class score uses its strongest spots,
    so a small crack is no longer averaged away over the whole cell
  * half of the training images get camera effects (tilt, shift, blur, grey blacks, uneven light)
  * thresholds and the best epoch are chosen on validation cells only
Files in models/v2: last.pt (to continue), best.pt, thresholds.json, log.csv, metrics_test.json. Phase 1 files are not touched.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

cv2.setNumThreads(1)
MEAN, STD, NC = 0.449, 0.226, 7
CLASSES = ["crack", "finger", "black_core", "thick_line", "short_circuit", "dislocation", "other", "DEFECTIVE"]


# ------------------------------------------------------------------ data
def photo(im, r, strong=False):
    """camera effects; returns the image and the 2x3 matrix used, so that the boxes can follow"""
    s = im.shape[0]; k = 1.6 if strong else 1.0
    M = cv2.getRotationMatrix2D((s / 2, s / 2), r.uniform(-4, 4) * k, r.uniform(.93, 1.10))
    M[:, 2] += r.uniform(-.03, .03, 2) * s * k
    f = cv2.warpAffine(im, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=int(r.integers(5, 40))).astype(np.float32)
    f = 255 * (f / 255) ** r.uniform(.75, 1.3) * r.uniform(.65, 1.1) + r.uniform(0, 30)
    t = r.uniform(0, 2 * np.pi); x = np.linspace(-1, 1, s, dtype=np.float32)
    f *= 1 + r.uniform(0, .25) * (np.cos(t) * x[None] + np.sin(t) * x[:, None])            # uneven light
    if r.random() < .4:
        f = cv2.GaussianBlur(f, (0, 0), r.uniform(.4, 1.1) * k)
    return f, M


class Cells(Dataset):
    def __init__(self, d, name, mode):
        self.path, self.x = str(d / f"{name}_x.npy"), None            # opened by each helper process itself (Windows)
        y = np.load(d / f"{name}_y.npy")
        self.y = np.concatenate([y, y.sum(1, keepdims=True) > 0], 1).astype(np.float32)
        self.boxes = json.loads((d / f"{name}_boxes.json").read_text()); self.mode = mode

    def __getstate__(self):
        return {**self.__dict__, "x": None}                          # never send the images to a helper process

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.x is None:
            self.x = np.load(self.path, mmap_mode="r")
        im = np.array(self.x[i]); s = im.shape[0]; m = None
        if self.mode == "train":
            r = np.random.default_rng(int(torch.randint(0, 2 ** 31, (1,))))
            m = np.zeros((160, 160, NC), np.uint8)
            for c, x0, y0, x1, y1 in self.boxes[i]:
                m[int(y0 * 160):max(int(np.ceil(y1 * 160)), int(y0 * 160) + 1),
                  int(x0 * 160):max(int(np.ceil(x1 * 160)), int(x0 * 160) + 1), int(c)] = 1
            if r.random() < .5:
                im, m = im[:, ::-1], m[:, ::-1]
            if r.random() < .5:
                im, m = im[::-1], m[::-1]
            im, m = np.ascontiguousarray(im), np.ascontiguousarray(m)
            if r.random() < .5:
                f, M = photo(im, r); M = M.copy(); M[:, 2] *= 160 / s
                m = cv2.warpAffine(m, M, (160, 160), flags=cv2.INTER_NEAREST)
            else:
                f = 255 * (im.astype(np.float32) / 255) ** r.uniform(.7, 1.3) * r.uniform(.8, 1.2)
            f = f + r.uniform(1, 5) * r.standard_normal(f.shape, dtype=np.float32)
        elif self.mode == "photo":
            f, _ = photo(im, np.random.default_rng(1000 + i))
        else:
            f = im.astype(np.float32)
        x = torch.from_numpy(((np.clip(f, 0, 255) / 255 - MEAN) / STD).astype(np.float32))[None]
        t = F.max_pool2d(torch.from_numpy(m.transpose(2, 0, 1).astype(np.float32)), 4) if m is not None else torch.zeros(1)
        return x, torch.from_numpy(self.y[i]), t


# ------------------------------------------------------------------ model
class Net(nn.Module):
    """MobileNetV3-Small + a light neck -> class scores and a 40x40 defect map (for 640 px input)"""

    def __init__(self, pretrained=True):
        super().__init__()
        try:
            m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        except Exception as e:
            sys.exit(f"Could not download the ImageNet start weights (internet needed once): {e}")
        c = m.features[0][0]; n = nn.Conv2d(1, 16, 3, 2, 1, bias=False); n.weight.data = c.weight.data.sum(1, keepdim=True)
        m.features[0][0] = n; self.f = m.features
        act = nn.Hardswish
        self.l8 = nn.Sequential(nn.Conv2d(24, 24, 3, 2, 1, groups=24, bias=False), nn.BatchNorm2d(24), nn.Conv2d(24, 64, 1))
        self.l16, self.l32 = nn.Conv2d(48, 64, 1), nn.Conv2d(576, 64, 1)
        self.mix = nn.Sequential(nn.BatchNorm2d(64), act(), nn.Conv2d(64, 64, 3, 1, 1, groups=64, bias=False),
                                 nn.Conv2d(64, 64, 1, bias=False), nn.BatchNorm2d(64), act())
        self.heat = nn.Conv2d(64, NC, 1); nn.init.constant_(self.heat.bias, -4.0)
        self.head = nn.Sequential(nn.Linear(576 + NC, 256), act(), nn.Dropout(.2), nn.Linear(256, NC + 1))

    def forward(self, x):
        f8 = f16 = None
        for i, b in enumerate(self.f):
            x = b(x)
            if i == 3: f8 = x
            if i == 8: f16 = x
        h = self.heat(self.mix(self.l8(f8) + self.l16(f16) + F.interpolate(self.l32(x), scale_factor=2.0, mode="nearest")))
        top = h.flatten(2).topk(6, dim=2)[0].mean(2)                 # strongest spots of each defect map
        out = self.head(torch.cat([x.mean((2, 3)), top], 1))
        return torch.cat([out[:, :NC] + top, out[:, NC:]], 1), h


def heat_loss(h, t):
    """focal loss: most of the map is empty"""
    p = torch.sigmoid(h); ce = F.binary_cross_entropy_with_logits(h, t, reduction="none")
    pt = p * t + (1 - p) * (1 - t); w = .75 * t + .25 * (1 - t)
    return (w * (1 - pt) ** 2 * ce).sum() / t.sum().clamp(min=20.0)


# ------------------------------------------------------------------ evaluation
def predict(net, dl, dev):
    net.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y, _ in dl:
            P.append(torch.sigmoid(net(x.to(dev))[0]).float().cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y).astype(int)


def auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def best_thr(y, p):
    if y.sum() < 3:
        return .95
    ts = np.linspace(.05, .95, 91)
    f = [2 * ((p >= t) & (y == 1)).sum() / max((p >= t).sum() + y.sum(), 1) for t in ts]
    return float(ts[int(np.argmax(f))])


def report(P, Y, thr, title):
    pred = P >= np.array(thr); out = {}
    print(f"\n=== {title} (n={len(Y)}) ===\n{'class':14s}{'cells':>7s}{'AUC':>7s}{'prec':>7s}{'recall':>8s}{'F1':>7s}")
    for k, c in enumerate(CLASSES):
        tp = int((pred[:, k] & (Y[:, k] == 1)).sum()); n, q = int(Y[:, k].sum()), int(pred[:, k].sum())
        pr, rc = tp / max(q, 1), tp / max(n, 1); f1 = 2 * tp / max(n + q, 1)
        out[c] = {"n": n, "found": tp, "auc": auc(Y[:, k], P[:, k]), "precision": pr, "recall": rc, "f1": f1}
        print(f"{c:14s}{n:7d}{out[c]['auc']:7.3f}{pr:7.3f}{rc:8.3f}{f1:7.3f}")
    d = Y[:, -1] == 1
    for name, q in (("DEFECTIVE output", pred[:, -1]), ("app rule (any output)", pred.any(1))):
        fa, ms = int((q & ~d).sum()), int((~q & d).sum())
        out[name] = {"accuracy": float((q == d).mean()), "false_alarms": fa, "good": int((~d).sum()), "missed": ms, "defective": int(d.sum())}
        print(f"{name:22s} accuracy {100*(q == d).mean():.1f}% | false alarms {fa}/{int((~d).sum())} | missed {ms}/{int(d.sum())}")
    return out


def crack_sizes(P, boxes, thr):
    L = np.array([max([np.hypot(b[3] - b[1], b[4] - b[2]) * 1024 for b in q if b[0] == 0], default=0) for q in boxes])
    out = {}
    for a, b in ((1, 60), (60, 100), (100, 150), (150, 250), (250, 2000)):
        k = (L >= a) & (L < b); out[f"{a}-{b}"] = [int((P[k, 0] >= thr[0]).sum()), int(k.sum())]
    print("cracks found by length (px of 1024):", out)
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2b")
    ap.add_argument("--out", default="models/v2")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dev == "cuda"
    if a.workers < 0:
        a.workers = 2
    d, out = Path(a.data), Path(a.out)
    if not (d / "report.json").exists():
        sys.exit(f"{d} is not ready. Run prep_v2.py first.")
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    mk = lambda n, mode: DataLoader(Cells(d, n, mode), batch_size=a.bs * (1 if mode == "train" else 2), shuffle=mode == "train",
                                    drop_last=mode == "train", **kw)

    if a.test:
        net = Net(False).to(dev); net.load_state_dict(torch.load(out / "best.pt", map_location=dev))
        t = json.loads((out / "thresholds.json").read_text()); thr = [t[c] for c in CLASSES]
        dl = mk("test", "eval"); P, Y = predict(net, dl, dev); np.save(out / "probs_test.npy", P)
        res = {"file": report(P, Y, thr, "TEST, original files"), "crack_sizes": crack_sizes(P, dl.dataset.boxes, thr)}
        if (d / "test_strict.npy").exists():
            k = np.load(d / "test_strict.npy"); res["strict"] = report(P[k], Y[k], thr, "TEST, only cells with no same-grain neighbour in training")
        P, Y = predict(net, mk("test", "photo"), dev); res["photo"] = report(P, Y, thr, "TEST, simulated camera photos")
        (out / "metrics_test.json").write_text(json.dumps(res, indent=2))
        print("\nPhase 1 model on the same cells (files): FP32 accuracy 92.9%, crack recall 0.477 | INT8 93.0%, 0.350")
        return

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dtr = mk("train", "train"); ytr = dtr.dataset.y; pos = ytr.sum(0).clip(min=1)
    print(f"device {dev} | train {len(ytr)} cells | cracks {int(ytr[:, 0].sum())} | {a.epochs} epochs", flush=True)
    net = Net().to(dev)
    pw = torch.tensor(np.clip((len(ytr) - pos) / pos, 1, 5), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dtr), pct_start=.2)
    scaler = torch.amp.GradScaler(enabled=amp); ep0, best = 0, -1.0
    if (out / "last.pt").exists() and not a.speed:
        s = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        if s["epochs"] != a.epochs or s["n"] != len(ytr):
            sys.exit(f"{out}/last.pt belongs to a different run. Use another folder, for example --out models/v2b")
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"]); ep0, best = s["ep"], s["best"]; torch.manual_seed(a.seed + ep0)
        print(f"continuing after epoch {ep0}, best so far {best:.4f}")
    if ep0 >= a.epochs:
        sys.exit("Training is already finished. Next: python train_v2.py --test")

    dva = None if a.speed else mk("val", "eval"); dvp = None if a.speed else mk("val", "photo")
    for ep in range(ep0, a.epochs):
        net.train(); t0, tot, n = time.time(), 0.0, 0
        for it, (x, y, m) in enumerate(dtr):
            if a.speed and it == 3:
                t0 = time.time()                                     # ignore the slow start
            x, y, m = x.to(dev), y.to(dev), m.to(dev); opt.zero_grad()
            with torch.autocast(dev, enabled=amp):
                o, h = net(x)
            loss = F.binary_cross_entropy_with_logits(o.float(), y, pos_weight=pw) + heat_loss(h.float(), m)
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            if not a.speed:
                sched.step()
            tot += loss.item() * len(x); n += len(x)
            if a.speed and it == 22:
                s = (time.time() - t0) / 20; e = s * len(dtr) / 60
                print(f"{s:.2f} s per batch -> about {e:.0f} min per epoch, {e * a.epochs / 60 * 1.1:.1f} hours for {a.epochs} epochs"); return
            if not a.speed and (it + 1) % 50 == 0:
                print(f"   epoch {ep+1} batch {it+1}/{len(dtr)}  loss {tot/n:.3f}  {(time.time()-t0)/60:.1f} min", flush=True)
        P, Y = predict(net, dva, dev); Q, _ = predict(net, dvp, dev)
        A, B = [auc(Y[:, k], P[:, k]) for k in range(8)], [auc(Y[:, k], Q[:, k]) for k in range(8)]
        use = [0, 1, 2, 3, 4, 5, 7]                                  # 'other' has too few cells to steer anything
        sc = float(np.nanmean([A[k] for k in use]) * .6 + np.nanmean([B[k] for k in use]) * .2 + A[0] * .2)
        print(f"epoch {ep+1:02d}/{a.epochs} loss {tot/n:.3f} | val AUC: crack {A[0]:.3f} (photo {B[0]:.3f}), "
              f"defective {A[7]:.3f} (photo {B[7]:.3f}) | score {sc:.4f} | {(time.time()-t0)/60:.0f} min", flush=True)
        with open(out / "log.csv", "a", newline="") as fh:
            csv.writer(fh).writerow([ep + 1, round(tot / n, 4), round(sc, 5)] + [round(v, 4) for v in A + B])
        if sc >= best:
            best = sc; torch.save(net.state_dict(), out / "best.pt")
            R, Z = np.concatenate([P, P, Q]), np.concatenate([Y, Y, Y])      # files count double, photos once
            thr = [best_thr(Z[:, k], R[:, k]) for k in range(8)]
            (out / "thresholds.json").write_text(json.dumps(dict(zip(CLASSES, thr)), indent=2)); print("   saved as best so far")
        tmp = out / "last.tmp"
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "ep": ep + 1, "best": best, "epochs": a.epochs, "n": len(ytr)}, tmp); tmp.replace(out / "last.pt")
    t = json.loads((out / "thresholds.json").read_text()); net.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    P, Y = predict(net, dva, dev); report(P, Y, [t[c] for c in CLASSES], "VALIDATION, best epoch")
    crack_sizes(P, dva.dataset.boxes, [t[c] for c in CLASSES])
    print("\nFinished. Next: python train_v2.py --test")


if __name__ == "__main__":
    main()
