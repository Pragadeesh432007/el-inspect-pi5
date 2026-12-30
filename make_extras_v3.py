"""Files that el_inspect_v3 and train_cell_finder.py need but that are not in the repository, because they contain
PVEL-AD cell pictures or other people's photos.

    python make_extras_v3.py samples        # el_inspect_v3/samples_640.npz: the demo cells (needs data/pvel_test, data/v2b)
    python make_extras_v3.py backgrounds    # data/backgrounds.npz: background photos for train_cell_finder.py (needs raw_rgb)
Existing files are never overwritten.
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def names(f):
    return [x.replace("\\", "/").split("/")[-1] for x in Path(f).read_text(encoding="utf-8").splitlines()]


def samples(out):
    """same demo cells as el_inspect_v2/sample_x.npy, at 640 px; cells that are copies of others are left out"""
    old, new = np.load("data/pvel_test/test_x.npy", mmap_mode="r"), np.load("data/v2b/test_x.npy", mmap_mode="r")
    sx, sy, y = np.load("el_inspect_v2/sample_x.npy"), np.load("el_inspect_v2/sample_y.npy"), np.load("data/v2b/test_y.npy")
    key, idx = lambda a: np.array(a[::16, ::16]).tobytes(), {}
    for i in range(len(old)):
        idx.setdefault(key(old[i]), []).append(i)
    nm, pos = names("data/pvel_test/test_files.txt"), {f: i for i, f in enumerate(names("data/v2b/test_files.txt"))}
    png, lab, files = [], [], []
    for k in range(len(sx)):
        hit = [i for i in idx.get(key(sx[k]), []) if np.array_equal(old[i], sx[k])]
        j = next((pos[nm[i]] for i in hit if nm[i] in pos), None)
        if j is None:
            continue
        assert (y[j] == sy[k]).all()
        png.append(cv2.imencode(".png", np.array(new[j]), [cv2.IMWRITE_PNG_COMPRESSION, 9])[1]); lab.append(y[j]); files.append(nm[hit[0]])
    np.savez(out, png=np.concatenate(png), n=[len(p) for p in png], y=np.array(lab), files=files)
    print(len(png), "demo cells ->", out)


def backgrounds(out):
    ph = [p for p in sorted(Path("raw_rgb").rglob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    np.random.default_rng(0).shuffle(ph); b = []
    for p in ph:
        g = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if g is None or min(g.shape) < 100:
            continue
        h, w = g.shape; s = min(w / 16, h / 9); cw, ch = int(16 * s), int(9 * s)
        g = g[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2]
        b.append(cv2.imencode(".jpg", cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA), [1, 85])[1])
        if len(b) >= 700:
            break
    np.savez(out, b=np.concatenate(b), n=[len(x) for x in b]); print(len(b), "backgrounds ->", out)


if __name__ == "__main__":
    todo = {"samples": (samples, "el_inspect_v3/samples_640.npz"), "backgrounds": (backgrounds, "data/backgrounds.npz")}
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        raise SystemExit(__doc__)
    fn, target = todo[sys.argv[1]]
    if Path(target).exists():
        raise SystemExit(f"{target} already exists, nothing done")
    fn(target)
