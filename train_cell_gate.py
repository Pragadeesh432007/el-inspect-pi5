"""Train the "is there an EL cell in view?" check (writes el_inspect_v2/cell_gate.npz).

    python train_cell_gate.py          # needs data/pvel, data/pvel_test, raw_rgb, el_inspect_v2; about 10 minutes

  Cells      PVEL-AD train cells, plain and with simulated camera effects (tilt, shift, zoom, blur, glare, moire)
  Not cells  ordinary photos of solar panels (raw_rgb), generated screens / text / walls / noise, and cell pictures
             that are too small or mostly out of view
  Held out   the snow and clean photo folders and all PVEL-AD test cells are never trained on
Thresholds come from PVEL-AD validation cells with camera effects: 99.5% of normally lit cells pass, 90% of mostly
dark ones (the rest are sent to the operator to check by hand). First run stores a sample in data/gate_pack.npz.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from sklearn.neural_network import MLPClassifier

V2 = Path("el_inspect_v2")
sys.path.insert(0, str(V2))
from cell_gate import CellGate, dark_share, gate_features  # noqa: E402

PACK = Path("data/gate_pack.npz")
rng = np.random.default_rng(0)


def camera(img, r=rng):
    """simulated photo of a cell shown on a screen"""
    s = 384
    a, z = r.uniform(-7, 7), r.uniform(0.80, 1.20)
    M = cv2.getRotationMatrix2D((s / 2, s / 2), a, z); M[:, 2] += r.uniform(-28, 28, 2)
    P = np.vstack([M, [r.uniform(-2e-4, 2e-4), r.uniform(-2e-4, 2e-4), 1]])
    f = cv2.warpPerspective(img, P, (s, s), flags=cv2.INTER_AREA, borderValue=int(r.integers(0, 35))).astype(np.float32)
    f = 255 * np.clip(f / 255, 0, 1) ** r.uniform(0.6, 1.6) * r.uniform(0.6, 1.25) + r.uniform(0, 25)
    y, x = np.mgrid[0:s, 0:s].astype(np.float32)
    if r.random() < .4:                                            # moire from photographing a screen
        k, t = r.uniform(.15, 1.2), r.uniform(0, np.pi)
        f *= 1 + r.uniform(.02, .10) * np.sin(k * (x * np.cos(t) + y * np.sin(t)))
    if r.random() < .3:                                            # soft reflection
        cx, cy, w = r.uniform(0, s), r.uniform(0, s), r.uniform(30, 90)
        f += r.uniform(20, 90) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * w * w))
    if r.random() < .5:
        f = cv2.GaussianBlur(f, (0, 0), r.uniform(.4, 2.0))
    return np.clip(f + r.normal(0, r.uniform(1, 6), f.shape), 0, 255).astype(np.uint8)


def square(g, r=None):
    """centre square, or a random square crop when r is given"""
    h, w = g.shape; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    if r is not None:
        s = int(s * r.uniform(.5, 1)); y, x = int(r.integers(0, h - s + 1)), int(r.integers(0, w - s + 1))
    return cv2.resize(g[y:y + s, x:x + s], (384, 384), interpolation=cv2.INTER_AREA)


def fake(r=rng):
    """generated non-cells: app windows with text, bars, blank walls, noise"""
    k = r.integers(0, 5); bg = int(r.integers(5, 245)); g = np.full((384, 384), bg, np.uint8)
    if k <= 1:
        for _ in range(r.integers(1, 7)):
            p, q = r.integers(0, 384, 2), r.integers(0, 384, 2)
            cv2.rectangle(g, tuple(map(int, p)), tuple(map(int, q)), int(r.integers(0, 256)), int(r.choice([-1, 1, 3])))
        for _ in range(r.integers(4, 28)):
            cv2.putText(g, "".join(r.choice(list("abcdeghinorstu EDPC0159"), r.integers(3, 25))),
                        tuple(map(int, r.integers(-40, 380, 2))), int(r.integers(0, 4)), r.uniform(.3, 1.6), int(r.integers(0, 256)),
                        int(r.integers(1, 4)), cv2.LINE_AA)
    elif k == 2:                                                   # lines / bars that could resemble busbars
        n, w = int(r.integers(2, 14)), int(r.integers(2, 20))
        for v in np.linspace(0, 383, n).astype(int):
            cv2.line(g, (0, int(v)), (383, int(v)), int(r.integers(0, 256)), w)
        if r.random() < .5:
            g = g.T.copy()
    elif k == 3:                                                   # wall / blurred scene
        g = cv2.resize(r.integers(0, 256, (int(r.integers(2, 9)),) * 2).astype(np.uint8), (384, 384), interpolation=cv2.INTER_CUBIC)
    else:
        g = np.clip(bg + cv2.GaussianBlur(r.normal(0, 1, (384, 384)), (0, 0), r.uniform(.5, 8)) * r.uniform(20, 400), 0, 255).astype(np.uint8)
    return camera(g, r)


def small_cell(cell, r=rng):
    """a cell picture that does NOT fill the view: too small, or mostly outside the frame (e.g. a dashboard)"""
    g = fake(r) if r.random() < .7 else np.full((384, 384), int(r.integers(0, 60)), np.uint8)
    n = int(384 * r.uniform(.15, .55)); c = cv2.resize(np.asarray(cell), (n, n), interpolation=cv2.INTER_AREA)
    if r.random() < .35:                                           # large, but only a part of it is visible
        n = int(384 * r.uniform(.7, 1.2)); c = cv2.resize(np.asarray(cell), (n, n), interpolation=cv2.INTER_AREA)
        x = int(r.choice([-1, 1]) * n * r.uniform(.55, .8)) + (384 - n) // 2; y = int(r.uniform(-.4, .4) * n) + (384 - n) // 2
    else:
        x, y = (int(v) for v in r.integers(-n // 4, 384 - 3 * n // 4, 2))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + n, 384), min(y + n, 384)
    g = g.copy(); g[y0:y1, x0:x1] = c[y0 - y:y1 - y, x0 - x:x1 - x]
    return camera(g, r) if r.random() < .6 else g


def panel(r=rng):
    """generated app window: rows of text on a flat, mostly dark background"""
    b=int(r.integers(5,60)) if r.random()<.75 else int(r.integers(180,250));g=np.full((384,384),b,np.uint8);y=int(r.integers(-30,20));lt=b<128
    f=int(r.integers(0,4));left=int(r.integers(-60,80))
    while y<384:
        h=int(r.integers(14,75))
        if r.random()<.45: cv2.rectangle(g,(left-10,y),(int(r.integers(200,420)),y+h),b+int(r.integers(4,30))*(1 if lt else -1),-1 if r.random()<.6 else 1)
        if r.random()<.25: cv2.line(g,(0,y),(384,y),b+int(r.integers(10,60))*(1 if lt else -1),1)
        if r.random()<.8: cv2.putText(g,"".join(r.choice(list("abcdeghinorstu EDPC0159"),r.integers(3,32))),(left+int(r.integers(0,30)),y+h//2+5),f,r.uniform(.3,1.5),int(r.integers(120,256)) if lt else int(r.integers(0,120)),int(r.integers(1,3)),cv2.LINE_AA)
        if r.random()<.15: x=int(r.integers(0,300));cv2.rectangle(g,(x,y),(x+int(r.integers(30,110)),y+22),int(r.integers(80,240)),-1)
        y+=h
    return camera(g,r)


def make_pack():
    r, out = np.random.default_rng(1), {}

    def pack(n, imgs):
        b = [cv2.imencode(".jpg", g, [1, 97])[1] for g in imgs]
        out[n], out[n + "_len"] = np.concatenate(b), np.array([len(x) for x in b])
    tr, y = np.load("data/pvel/train_x.npy", mmap_mode="r"), np.load("data/pvel/train_y.npy")
    i = np.unique(np.r_[r.choice(len(tr), 2300, replace=False),
                        r.choice(np.where(y[:, [2, 5, 6]].sum(1) > 0)[0], 700, replace=False)])
    pack("tr", [tr[k] for k in i]); pack("va", list(np.load("data/pvel/val_x.npy", mmap_mode="r")))
    te = np.load("data/pvel_test/test_x.npy", mmap_mode="r"); i = np.sort(r.choice(len(te), 2000, replace=False))
    pack("te", [te[k] for k in i]); out["te_y"] = np.load("data/pvel_test/test_y.npy")[i]
    photos = {"ph": [], "held": []}
    for p in sorted(Path("raw_rgb").rglob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            g = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
            if g is None or min(g.shape) < 90:
                continue
            s = 700 / max(g.shape); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
            photos["held" if any(k in str(p).lower() for k in ("snow", "clean")) else "ph"].append(g)
    for k, v in photos.items():
        pack(k, v)
    np.savez(PACK, **out)


def main():
    if not PACK.exists():
        make_pack()
    D, L = np.load(PACK), {}
    for k in ("tr", "va", "te", "ph", "held"):
        o, b = np.r_[0, np.cumsum(D[k + "_len"])], D[k]
        L[k] = [cv2.imdecode(b[p:q], 0) for p, q in zip(o[:-1], o[1:])]
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(V2 / "pvel_int8_loc.onnx"), opt, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    fmap = lambda i: sess.run(None, {name: ((i.astype(np.float32) / 255 - .449) / .226)[None, None]})[1]
    feats = lambda imgs: np.stack([gate_features(i, fmap(i)) for i in imgs])
    vis = lambda imgs: [np.asarray(i) for i in imgs if np.asarray(i).std() >= 14]
    P, r = vis(L["tr"]), rng
    pos = P[::3] + vis([camera(i) for i in P] + [camera(i) for i in P[::2]])
    neg = vis([square(g, r) for g in L["ph"] for _ in range(2)] + [fake() for _ in range(1200)]
              + [panel(r) for _ in range(1800)] + [small_cell(P[i]) for i in r.choice(len(P), 1300)])
    print(f"train: {len(pos)} cell images, {len(neg)} non-cell images", flush=True)
    Z, t = np.r_[feats(pos), feats(neg)], np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    mu, sd = Z.mean(0), Z.std(0) + 1e-3; Z = np.clip((Z - mu) / sd, -8, 8)
    w = {"mu": mu.astype(np.float16), "sd": sd.astype(np.float16), "n": 3, "thr_lit": 0.0, "thr_dark": 0.0}
    for q in range(3):
        m = MLPClassifier((32,), alpha=3.0, early_stopping=True, random_state=q, max_iter=60).fit(Z, t)
        w |= {f"W0{q}": m.coefs_[0].astype(np.float16), f"b0{q}": m.intercepts_[0].astype(np.float32),
              f"W1{q}": m.coefs_[1].astype(np.float32), f"b1{q}": m.intercepts_[1].astype(np.float32)}
    out = V2 / "cell_gate.npz"; np.savez(out, **w); gate = CellGate(out)
    q = np.random.default_rng(77)
    va = vis([camera(i, q) for i in L["va"]])
    s, dk = np.array([gate.score(x) for x in feats(va)]), np.array([dark_share(i) >= .5 for i in va])
    w["thr_lit"], w["thr_dark"] = np.percentile(s[~dk], .5), np.percentile(s[dk], 10)
    np.savez(out, **w); gate = CellGate(out)
    print(f"thresholds: lit {gate.thr_lit:.2f}, dark {gate.thr_dark:.2f}")

    def show(title, imgs, want):
        res = np.array([gate.check(i, fmap(i))[0] for i in imgs])
        print(f"{title:44s} accepted {int(res.sum()):5d} of {len(res):5d} = {100*res.mean():5.1f}%  (want {want})", flush=True)
        return res
    keep = [j for j, i in enumerate(L["te"]) if i.std() >= 14]; te, ty = [L["te"][j] for j in keep], D["te_y"][keep]
    print(f"near-black test cells, always 'check by hand': {len(L['te']) - len(te)} of {len(L['te'])}")
    show("test cells, original file", te, 100)
    res = show("test cells, camera effects", [camera(i, q) for i in te], 100)
    for c, n in enumerate(["crack", "finger", "black_core", "thick_line", "short_circuit", "dislocation"]):
        m = ty[:, c] == 1; print(f"      {n:14s} {int(res[m].sum())} of {int(m.sum())}")
    m = ty.sum(1) == 0; print(f"      {'good':14s} {int(res[m].sum())} of {int(m.sum())}")
    show("held-out photos (snow, clean)", vis([square(g) for g in L["held"]]), 0)
    show("new generated screens and walls", vis([fake(q) for _ in range(400)] + [panel(q) for _ in range(400)]), 0)
    show("cells too small or mostly out of view", vis([small_cell(i, q) for i in L["te"][:600]]), 0)


if __name__ == "__main__":
    main()
