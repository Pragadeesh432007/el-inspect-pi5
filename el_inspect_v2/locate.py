"""Defect localisation for the existing classifier: no retraining, no box labels.

The INT8 classifier already computes a 12x12x576 feature map just before it averages it away. add_feature_output()
exposes that map as a second model output (the class scores do not change). heatmap() then asks: "which positions
pushed this class's score up?" That is Grad-CAM, written in closed form because the head is only two small layers,
so it needs numpy and no autograd on the Pi.

The box is APPROXIMATE (one map position covers 32x32 of 384x384 pixels). It is a stand-in until a detector is
trained on the PVEL-AD bounding boxes.
"""
from pathlib import Path

import numpy as np

SIZE = 384


def add_feature_output(src, dst, head_npz, fp32):
    """Run once on a PC (needs the onnx package). fp32 = the float model the head weights are read from."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(src)
    gap = [n for n in m.graph.node if n.op_type == "GlobalAveragePool"][-1]
    m.graph.output.append(helper.make_tensor_value_info(gap.input[0], TensorProto.FLOAT, None))
    onnx.save(m, dst)
    w = {i.name: numpy_helper.to_array(i) for i in onnx.load(fp32).graph.initializer}
    np.savez(head_npz, W0=w["classifier.0.weight"], b0=w["classifier.0.bias"], W1=w["classifier.3.weight"])


class Locator:
    def __init__(self, head_npz):
        h = np.load(head_npz)
        self.W0, self.b0, self.W1 = h["W0"], h["b0"], h["W1"]

    def heatmap(self, feat, k):
        """feat 1x576x12x12, k = class index -> 12x12 map in [0,1]"""
        A = feat[0]
        z = self.W0 @ A.mean((1, 2)) + self.b0
        dh = np.where(z <= -3, 0, np.where(z >= 3, 1, (2 * z + 3) / 6))      # derivative of hard-swish
        w = (self.W1[k] * dh) @ self.W0                                     # d score / d channel
        cam = np.maximum(np.tensordot(w, A, 1), 0)
        return cam / cam.max() if cam.max() > 0 else cam

    def box(self, cam, level=0.5):
        """Bounding box (x0,y0,x1,y1 in 384-px coordinates) of the hot region holding the peak, or None."""
        if cam.max() <= 0:
            return None
        hot, (r, c) = cam >= level, np.unravel_index(cam.argmax(), cam.shape)
        seen, todo = set(), [(int(r), int(c))]
        while todo:
            p = todo.pop()
            if p in seen or not (0 <= p[0] < cam.shape[0] and 0 <= p[1] < cam.shape[1]) or not hot[p]:
                continue
            seen.add(p)
            todo += [(p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)]
        rs, cs, s = [p[0] for p in seen], [p[1] for p in seen], SIZE // cam.shape[0]
        return [min(cs) * s, min(rs) * s, (max(cs) + 1) * s, (max(rs) + 1) * s]


def region_name(b):
    """'upper left', 'centre' ... from the box centre"""
    x, y = (b[0] + b[2]) / 2 / SIZE, (b[1] + b[3]) / 2 / SIZE
    v = "upper" if y < 1 / 3 else "lower" if y > 2 / 3 else ""
    h = "left" if x < 1 / 3 else "right" if x > 2 / 3 else ""
    return (v + " " + h).strip() or "centre"


if __name__ == "__main__":
    d = Path(".")
    add_feature_output(d / "pvel_int8.onnx", d / "pvel_int8_loc.onnx", d / "head.npz", d / "pvel_fp32.onnx")
    print("wrote pvel_int8_loc.onnx and head.npz")
