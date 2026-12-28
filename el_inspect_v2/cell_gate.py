"""Is there an EL cell in view? Runs before a live camera frame or an uploaded image is reported.

The defect classifier has only seen EL cells, so without this check it calls any other scene DEFECTIVE. The gate
reuses the 12x12x576 feature map the classifier has already computed, plus a 48x48 thumbnail, so it needs numpy only.
Trained by train_cell_gate.py (weights in cell_gate.npz).

Mostly dark frames are the hard case: a dead or short-circuited cell can look like a dark, empty scene. Those get
their own threshold, and the operator is told to check by hand instead of getting a verdict.
"""
import numpy as np

MSG_NONE = "No EL cell found in view. Move closer so that one cell fills the frame, straight on."
MSG_DARK = "Mostly dark image: this may be a dead cell, or no cell in view. Check by hand."


def dark_share(cell):
    c = np.asarray(cell)
    return float((c[24:-24, 24:-24] < np.percentile(c, 99) * 0.35).mean())


def gate_features(cell, feat):
    """cell 384x384 uint8, feat 1x576x12x12 -> 6912 numbers (overall, 4 row bands, 3 column bands, thumbnail)"""
    f = feat[0]
    q = np.asarray(cell, np.float32).reshape(48, 8, 48, 8).mean((1, 3))
    q = (q - q.mean()) / (q.std() + 8)
    return np.concatenate([f.mean((1, 2)), f.reshape(576, 4, 3, 12).mean((2, 3)).ravel(),
                           f.reshape(576, 12, 3, 4).mean((1, 3)).ravel(), q.ravel()]).astype(np.float32)


class CellGate:
    def __init__(self, path):
        z = np.load(path)
        self.mu, self.sd = z["mu"].astype(np.float32), z["sd"].astype(np.float32)
        self.net = [tuple(z[f"{k}{i}"].astype(np.float32) for k in ("W0", "b0", "W1", "b1")) for i in range(int(z["n"]))]
        self.thr_lit, self.thr_dark = float(z["thr_lit"]), float(z["thr_dark"])

    def score(self, x):
        x = np.clip((x - self.mu) / self.sd, -8, 8)
        return float(np.mean([(np.maximum(x @ W0 + b0, 0) @ W1 + b1)[0] for W0, b0, W1, b1 in self.net]))

    def check(self, cell, feat):
        """-> (is_cell, score, message)"""
        if np.asarray(cell).std() < 14:                    # nothing visible at all
            return False, None, MSG_DARK if np.asarray(cell).mean() < 60 else MSG_NONE
        dark, s = dark_share(cell) >= 0.5, self.score(gate_features(cell, feat))
        ok = s >= (self.thr_dark if dark else self.thr_lit)
        return ok, round(s, 2), "" if ok else (MSG_DARK if dark else MSG_NONE)
