"""Turn models/v2/best.pt into the two files for the Pi: FP32 and INT8 ONNX.  (run train_v2.py first)

    python export_v2.py                     # writes pi_v2/pvel_v2_fp32.onnx, pvel_v2_int8.onnx and their thresholds

INT8 is calibrated on training cells. The layers kept in FP32 and the thresholds are chosen on validation cells, files
and simulated photos together, exactly as in train_v2.py. Test cells are not used here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

import train_v2 as T


def run(path, ds, threads=0):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    z = np.concatenate([s.run(["logits"], {"image": ds[i][0].numpy()[None]})[0] for i in range(len(ds))])
    return 1 / (1 + np.exp(-z))


class Reader(CalibrationDataReader):
    def __init__(self, X):
        self.X, self.i, self.end = X, 0, len(X)

    def __len__(self):
        return len(self.X)

    def set_range(self, start_index, end_index):                # lets ONNX Runtime work in small groups (less memory)
        self.i, self.end = start_index, min(end_index, len(self.X))

    def get_next(self):
        if self.i >= self.end:
            return None
        x = self.X[self.i]; self.i += 1
        return {"image": ((x.astype(np.float32) / 255 - T.MEAN) / T.STD)[None, None]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2b")
    ap.add_argument("--model", default="models/v2")
    ap.add_argument("--out", default="pi_v2")
    ap.add_argument("--n-calib", type=int, default=180)
    a = ap.parse_args()
    d, m, out = Path(a.data), Path(a.model), Path(a.out); out.mkdir(exist_ok=True)
    net = T.Net(False); net.load_state_dict(torch.load(m / "best.pt", map_location="cpu")); net.eval()
    fp = out / "pvel_v2_fp32.onnx"
    torch.onnx.export(net, torch.zeros(1, 1, 640, 640), str(fp), input_names=["image"], output_names=["logits", "map"],
                      opset_version=17, dynamo=False)
    g = onnx.load(str(fp)); onnx.checker.check_model(g)
    X = np.load(d / "train_x.npy", mmap_mode="r"); y = np.load(d / "train_y.npy"); r = np.random.default_rng(0)
    k = r.choice(np.where(y[:, 0] == 1)[0], a.n_calib // 3, replace=False)
    k = np.r_[k, r.choice(len(X), a.n_calib - len(k), replace=False)]; cal = [np.array(X[i]) for i in sorted(k)]

    conv = [n.name for n in g.graph.node if n.op_type == "Conv"]
    rest = [n.name for n in g.graph.node if n.op_type not in ("Conv", "Gemm", "MatMul")]
    head = [n.name for n in g.graph.node if n.op_type in ("Gemm", "MatMul")] + conv[-1:]
    file, photo = T.Cells(d, "val", "eval"), T.Cells(d, "val", "photo"); Y = file.y.astype(int)
    print(f"{len(conv)} convolutions, {len(cal)} calibration cells, {len(Y)} validation cells")

    def judge(path, tag):
        P, Q = run(path, file), run(path, photo); R, Z = np.concatenate([P, P, Q]), np.concatenate([Y, Y, Y])
        thr = [T.best_thr(Z[:, c], R[:, c]) for c in range(8)]
        print(f"\n##### {tag}: {Path(path).stat().st_size/1e6:.2f} MB")
        T.report(P, Y, thr, "validation files"); T.crack_sizes(P, file.boxes, thr)
        f1 = [2 * ((P[:, c] >= thr[c]) & (Y[:, c] == 1)).sum() / max((P[:, c] >= thr[c]).sum() + Y[:, c].sum(), 1) for c in (0, 1, 2, 3, 4, 5, 7)]
        return float(np.mean(f1) + f1[0]), thr
    _, thr = judge(fp, "FP32"); (out / "thresholds_v2_fp32.json").write_text(json.dumps(dict(zip(T.CLASSES, thr)), indent=2))
    best = None
    for tag, keep in (("INT8, first 2 convolutions FP32", conv[:2]), ("INT8, first 5 convolutions + outputs FP32", conv[:5] + head)):
        p = out / f"tmp_{len(keep)}.onnx"
        quantize_static(str(fp), str(p), Reader(cal), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                        nodes_to_exclude=keep, extra_options={"CalibStridedMinMax": 4, "CalibMovingAverage": True})
        sc, thr = judge(p, tag)
        if best is None or sc > best[0]:
            best = (sc, thr, p, tag)
    (out / "pvel_v2_int8.onnx").write_bytes(best[2].read_bytes())
    (out / "thresholds_v2_int8.json").write_text(json.dumps(dict(zip(T.CLASSES, best[1])), indent=2)); print("\nINT8 chosen on validation:", best[3])


if __name__ == "__main__":
    main()
