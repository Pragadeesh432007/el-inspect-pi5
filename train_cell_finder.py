"""Train the small network that finds the four corners of the EL cell in a camera frame (writes cell_finder.onnx).

    python train_cell_finder.py           # needs data/v2b/val_x.npy and data/backgrounds.npz; under an hour on a CPU
Training frames are generated: a cell picture (PVEL-AD validation cells only, never test cells) is put on a photo, a
generated screen or a plain background, then tilted, resized, blurred and lit unevenly. A quarter shows no cell.
Input 1x1x198x352: the 1280x720 frame at 1/4 size with a 10% border, so corners just outside the frame can be found too.
Output: 8 numbers (x, y of top-left, top-right, bottom-right, bottom-left, as a share of the frame) and "is there a cell".
"""
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

cv2.setNumThreads(1)
FW, FH, PX, PY = 320, 180, 16, 9                          # frame size for the network, border on each side
W, H = FW + 2 * PX, FH + 2 * PY
CORNERS = np.float32([[27, 29], [617, 29], [617, 621], [27, 621]])     # the cell inside the 640 px pictures


def screen(r):
    """generated app window or plain surface, 480x270"""
    g = np.full((270, 480), int(r.choice([r.integers(0, 60), r.integers(180, 256), r.integers(0, 256)])), np.uint8)
    for _ in range(int(r.integers(0, 10))):
        a, b = r.integers(0, [480, 270]), r.integers(0, [480, 270])
        cv2.rectangle(g, tuple(map(int, a)), tuple(map(int, b)), int(r.integers(0, 256)), int(r.choice([-1, 1, 2])))
    for _ in range(int(r.integers(0, 12))):
        cv2.putText(g, "".join(r.choice(list("abcdeghinorstu EDPC0159"), r.integers(3, 25))), tuple(map(int, r.integers(-20, 270, 2))),
                    int(r.integers(0, 4)), r.uniform(.3, 1.2), int(r.integers(0, 256)), int(r.integers(1, 3)), cv2.LINE_AA)
    return g


class Frames(torch.utils.data.Dataset):
    def __init__(self, cells, bg, n, seed):
        self.c, self.b, self.n, self.seed = cells, bg, n, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        r = np.random.default_rng(self.seed * 1_000_003 + i); S = 1.5                       # drawn at 480x270
        k = r.random(); g = self.b[int(r.integers(len(self.b)))] if k < .4 else screen(r) if k < .75 else np.full((270, 480), int(r.integers(0, 90)), np.uint8)
        f, q, ok = g.astype(np.float32) * r.uniform(.3, 1), np.zeros((4, 2), np.float32), 0.0
        if r.random() < .75:
            j = int(r.integers(len(self.c))); im = self.c[j]
            if r.random() < .5: im = im[:, ::-1]
            if r.random() < .5: im = im[::-1]
            im = np.ascontiguousarray(im); n = im.shape[0]
            a = np.deg2rad(r.normal(0, 9) if r.random() < .8 else r.uniform(-40, 40)); s = 270 * r.uniform(.42, 1.22)
            c = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * s / 2 * (1 + r.normal(0, .035, (4, 2)))
            ctr = [240 + r.normal(0, 45), 135 + r.normal(0, 14)]
            p = (c @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + ctr).astype(np.float32)
            M = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), p)
            e = int(n * r.uniform(0, .035)) if r.random() < .5 else 0                      # part of the black margin may be hidden
            m = np.zeros((n, n), np.uint8); m[e:n - e, e:n - e] = 255
            m = cv2.warpPerspective(m, M, (480, 270)); w = cv2.warpPerspective(im, M, (480, 270), flags=cv2.INTER_AREA)
            f = np.where(m > 127, w.astype(np.float32), f)
            q = cv2.perspectiveTransform((CORNERS * n / 640)[None], M)[0] / [480, 270]
            ok = float(im.mean() > 14 and q.min() > -.08 and q.max() < 1.08)
            if r.random() < .15:                                                          # a window bar over the edge
                y = int(p[:, 1].min()); cv2.rectangle(f, (0, y - 20), (480, y + int(r.integers(0, 12))), float(r.integers(20, 256)), -1)
        f = 255 * np.clip(f / 255, 0, 1) ** r.uniform(.6, 1.5) * r.uniform(.5, 1.2) + r.uniform(0, 35)
        t = r.uniform(0, 6.28); x, y = np.linspace(-1, 1, 480)[None], np.linspace(-1, 1, 270)[:, None]
        f = f * (1 + r.uniform(0, .45) * (np.cos(t) * x + np.sin(t) * y))
        if r.random() < .3:                                                               # reflection on the screen
            cx, cy, w = r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(.1, .5); f = f + r.uniform(20, 130) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / w ** 2)
        f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), r.uniform(.3, 2.0)); f = cv2.resize(f, (FW, FH), interpolation=cv2.INTER_AREA)
        f = np.clip(f + r.normal(0, r.uniform(.5, 5), f.shape), 0, 255)
        z = np.zeros((H, W), np.float32); z[PY:-PY, PX:-PX] = f / 255
        return torch.from_numpy(z)[None], torch.from_numpy(q.astype(np.float32).ravel()), torch.tensor(ok, dtype=torch.float32)


def cb(i, o, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


def ds(i, o, s=1):
    return nn.Sequential(cb(i, i, s, i), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class Finder(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(cb(1, 16, 2), ds(16, 32, 2), ds(32, 32))                    # 1/4
        self.b = nn.Sequential(ds(32, 64, 2), ds(64, 64)); self.c = nn.Sequential(ds(64, 96, 2), ds(96, 96), ds(96, 96))
        self.d = nn.Sequential(ds(96, 128, 2), ds(128, 128), ds(128, 128))
        self.ctx = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(128, 64, 1)); self.D = nn.Conv2d(128, 64, 1)
        self.C, self.B, self.A = nn.Conv2d(96, 64, 1), nn.Conv2d(64, 64, 1), nn.Conv2d(32, 64, 1)
        self.m1, self.m2, self.m3 = ds(64, 64), ds(64, 64), ds(64, 48); self.h = nn.Conv2d(48, 4, 1)
        self.p = nn.Sequential(nn.Linear(128, 32), nn.ReLU(True), nn.Linear(32, 1))
        gx = (torch.arange(W // 4) * 4 + 2 - PX) / FW; gy = (torch.arange((H + 3) // 4) * 4 + 2 - PY) / FH
        self.register_buffer("gx", gx.float()); self.register_buffer("gy", gy.float())

    def forward(self, x):
        x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + .05)
        a = self.a(x); b = self.b(a); c = self.c(b); d = self.d(c); up = lambda t, s: F.interpolate(t, size=s.shape[2:], mode="nearest")
        u = self.m1(up(self.D(d) + self.ctx(d), c) + self.C(c)); u = self.m2(up(u, b) + self.B(b)); u = self.m3(up(u, a) + self.A(a))
        h = self.h(u); s = torch.softmax(h.flatten(2), 2).view_as(h)
        X, Y = (s.sum(2) * self.gx).sum(2), (s.sum(3) * self.gy).sum(2)
        return torch.stack([X, Y], 2).flatten(1), self.p(d.mean((2, 3)))[:, 0], s


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 40
    V = np.load("data/v2b/val_x.npy", mmap_mode="r"); C = np.stack([cv2.resize(np.array(v), (360, 360), interpolation=cv2.INTER_AREA) for v in V])
    z = np.load("data/backgrounds.npz"); e = np.r_[0, np.cumsum(z["n"])]; bg = [cv2.imdecode(z["b"][a:b], 0) for a, b in zip(e[:-1], e[1:])]
    r = np.random.default_rng(0).permutation(len(C)); tr, ho = C[r[150:]], C[r[:150]]
    torch.manual_seed(0); net = Finder(); print(sum(p.numel() for p in net.parameters()), "parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3); t0, ep, hold = time.time(), 0, Frames(ho, bg[:80], 1000, 999)
    mk = lambda d, sh: torch.utils.data.DataLoader(d, 64, num_workers=2, shuffle=sh)
    gx, gy = net.gx[None, None, None], net.gy[None, None, :, None]
    while (f := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups:
            g["lr"] = 3e-3 * min(1, (ep + 1) / 3) * (.5 * (1 + np.cos(np.pi * f)) + .01)
        net.train()
        for x, q, ok in mk(Frames(tr, bg[80:], 6400, ep), False):
            p, v, s = net(x); t = q.view(-1, 4, 2)
            k = torch.exp(-(((gx - t[..., 0, None, None]) * FW) ** 2 + ((gy - t[..., 1, None, None]) * FH) ** 2) / (2 * 5. ** 2)); k = k / (k.sum((2, 3), keepdim=True) + 1e-6)
            l1 = ((p - q).abs() * torch.tensor([16., 9.] * 4)).mean(1); kl = -(k * torch.log(s + 1e-9)).sum((2, 3)).mean(1)
            loss = ((l1 * 2 + .3 * kl) * ok).sum() / ok.sum().clamp(min=1) + F.binary_cross_entropy_with_logits(v, ok)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step()
        ep += 1
        if ep % 3 == 0 or f > .93:
            net.eval(); O = []
            with torch.no_grad():
                for x, q, ok in mk(hold, False):
                    p, v, _ = net(x); O.append((((p - q).view(-1, 4, 2) * torch.tensor([1280., 720.])).norm(dim=2).amax(1), v, ok))
            d, v, ok = (torch.cat(o).numpy() for o in zip(*O)); y = ok > .5
            print(f"epoch {ep} {(time.time()-t0)/60:.0f} min | worst corner error, px of 1280: median {np.median(d[y]):.1f}, 90% {np.percentile(d[y], 90):.1f} | "
                  f"cell seen {(v[y] > 0).mean():.3f}, false {(v[~y] > 0).mean():.3f}", flush=True)
            torch.save(net.state_dict(), "cell_finder.pt")
    net.eval(); torch.onnx.export(net, torch.zeros(1, 1, H, W), "cell_finder.onnx", input_names=["frame"], output_names=["corners", "seen", "maps"], opset_version=17, dynamo=False)


if __name__ == "__main__":
    main()
