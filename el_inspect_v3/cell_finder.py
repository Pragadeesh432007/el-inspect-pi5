"""Finds the EL cell in a camera frame, straightens it and cuts it out (numpy, pillow, onnxruntime).

A small network (cell_finder.onnx, trained by train_cell_finder.py) marks the four corners of the cell. The cell is then
warped to the position it has in the training images, so tilt, distance and slanted views matter much less.
Checks: all four corners in view, large enough, sharp enough, and the usual busbar pattern (cell_template.npy).
"""
import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = 640
EDGE = (27, 29, 617, 621)                    # where the cell lies in the 640 px training images (left, top, right, bottom)
FW, FH, PX, PY = 320, 180, 16, 9             # network input: frame size and border, as in train_cell_finder.py
MIN_MATCH = 0.50                             # busbar pattern: correlation with the average good cell
MIN_SIDE = 300                               # shortest cell side in px of a 1280x720 frame
MIN_SHARP = 0.058                            # simulated blur: accuracy drops clearly below about 0.06
OUT = -0.004                                 # all corners must lie at least this far (share of the frame) inside the view

MSG_CUT = "Adjust the camera: the cell is cut off. Move back until all four edges of the cell are in view."
MSG_FAR = "Adjust the camera: the cell is too small in the view. Move closer, but keep all four edges in view."
MSG_BLUR = "Adjust the camera: the picture is blurred. Hold still and let the camera focus."


def _smooth(q, r=8):
    """local mean, so that uneven light does not count"""
    p = np.pad(q, r, mode="edge"); t = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0))); w = 2 * r + 1
    return (t[w:, w:] - t[:-w, w:] - t[w:, :-w] + t[:-w, :-w]) / w ** 2


def pattern(cell):
    q = np.asarray(Image.fromarray(cell).resize((64, 64), Image.BOX), np.float32)
    return q - _smooth(q)


def match(cell, tpl):
    q = pattern(cell)
    return float((q * tpl).sum() / (np.sqrt((q * q).sum() * (tpl * tpl).sum()) + 1e-6))


def sharpness(cell):
    """fine detail compared with medium detail; hardly depends on brightness"""
    a = np.asarray(Image.fromarray(cell).resize((320, 320), Image.BOX), np.float32)[20:-20, 20:-20]
    return float(np.mean((a[1:] - a[:-1]) ** 2) / (np.mean((a[6:] - a[:-6]) ** 2) + 1e-6))


def fingerprint(cell):
    """grain pattern without busbars and brightness; the product of two is about 0.92-1 for the same cell, else below 0.9"""
    q = np.asarray(Image.fromarray(cell).resize((32, 32), Image.BOX), np.float32)
    q = q - _smooth(q, 4); q = q - q.mean(1, keepdims=True)
    return q / np.sqrt((q * q).sum() + 1e-6)


def warp(img, quad):
    """quad: corners top-left, top-right, bottom-right, bottom-left in frame px -> 640x640 cell picture"""
    l, t, r, b = EDGE; A, y = [], []
    for (u, v), (x, z) in zip([(l, t), (r, t), (r, b), (l, b)], quad):
        A += [[u, v, 1, 0, 0, 0, -u * x, -v * x], [0, 0, 0, u, v, 1, -u * z, -v * z]]; y += [x, z]
    return np.asarray(img.transform((SIZE, SIZE), Image.PERSPECTIVE, np.linalg.solve(np.array(A, float), np.array(y, float)),
                                    Image.BICUBIC), np.uint8)


class CellFinder:
    def __init__(self, folder, threads=4):
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(folder / "cell_finder.onnx"), so, providers=["CPUExecutionProvider"])
        self.tpl = np.load(folder / "cell_template.npy")

    def corners(self, frame):
        """2-D uint8 frame (16:9) -> corners in frame px (4x2), score (above 0: a cell with its corners in view)"""
        h, w = frame.shape; x = np.zeros((1, 1, FH + 2 * PY, FW + 2 * PX), np.float32)
        x[0, 0, PY:-PY, PX:-PX] = np.asarray(Image.fromarray(frame).resize((FW, FH), Image.BOX), np.float32) / 255
        c, s = self.net.run(["corners", "seen"], {"frame": x})
        return c[0].reshape(4, 2) * [w, h], float(s[0])

    def find(self, frame):
        """-> (cell 640x640 or None, message, info)"""
        q, seen = self.corners(frame); h, w = frame.shape; info = {"seen": round(seen, 2), "corners": np.round(q).astype(int).tolist()}
        s = np.roll(q, -1, 0) - q; n = np.linalg.norm(s, axis=1); t = np.roll(s, -1, 0)
        turn = (s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]) / (n * np.roll(n, -1) + 1e-6)          # 1 = right angle
        if seen < 0 or n.min() < 60 or turn.min() < .8 or n.max() / n.min() > 1.45:
            return None, "", info
        img = Image.fromarray(frame); cells = [warp(img, np.roll(q, -k, 0)) for k in (0, 1)]  # busbars may run up and down
        m = [match(c, self.tpl) for c in cells]; k = int(np.argmax(m)); cell = cells[k]
        info |= {"match": round(m[k], 2), "side": int(n.min() * 1280 / w), "sharp": round(sharpness(cell), 3)}
        cut = (q / [w, h]).min() < -OUT or (q / [w, h]).max() > 1 + OUT
        if m[k] < MIN_MATCH:
            if not cut and info["side"] >= MIN_SIDE:
                info["dark"] = cells[0]                    # mostly dark cells hardly show the busbars: the app decides
            return None, "", info
        if cut:
            return None, MSG_CUT, info
        if info["side"] < MIN_SIDE:
            return None, MSG_FAR, info
        if info["sharp"] < MIN_SHARP:
            return None, MSG_BLUR, info
        return cell, "", info
