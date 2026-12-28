# EL Inspect v2: Phase 2 PoC

Built on the Phase 1 app. Same trained model, no retraining.

## Run on a laptop (Windows or Linux)
    pip install numpy pillow onnxruntime
    python pvel_app.py --app --serve 8000
Open http://localhost:8000. With no Pi camera it switches to the 300 bundled test cells. "Upload image" takes any EL cell image.

## Run on the Raspberry Pi 5
Copy this folder to the Pi beside the old `pi_bundle` (keep that one as the fallback), then:

    source ~/venv/bin/activate
    cd ~/el_inspect_v2
    python pvel_app.py --app --serve 8000 --smooth 3

Llama is picked up from `~/executorch-deployment`, as before. Stop the Phase 1 service first if it is running:
`sudo systemctl stop el-inspect`. When happy with v2, `bash install_autostart.sh` points the service here.

## What is new
| Feature | How it works |
|---|---|
| Approximate defect position | `locate.py` reads the model's own 12x12 feature map (Grad-CAM in closed form). Class scores are unchanged |
| Dead-area measurement | Percent of the cell emitting almost no light, for black core and short circuit. On camera frames the limit follows the brightness range of the frame, and black core / short circuit need at least 8% dark area (our own rule). Reflections on the screen lower the reading |
| Size-based severity | Black core under 25% dead area is Medium, otherwise High. The 25% is our own limit |
| Cell alerts | Every High severity cell, with Acknowledge |
| Process alerts | Same defect in 4 of the last 10 cells: tells the operator what to check |
| Logs | `alert_log.csv` (raised / acknowledged); `inspection_log.csv` gains dead area and boxes |
| Cell-in-view check | `cell_gate.py`: camera frames and uploads that show no EL cell give "No cell in view" instead of a false DEFECTIVE; mostly dark, doubtful images give "Check by hand". No count, alert or advisory for these frames. Switch off with `--no-gate` |
| Safer advisory | Llama gets our own impact text for each severity. Lines with invented numbers, "no effect" claims, or a cause for an unknown defect type are replaced by rule text |
| Bug fix | `--smooth 3` averaged scores across DIFFERENT demo cells and uploads. It now applies to the live camera only |

## Measured on the Raspberry Pi 5 (4 GB), 27-28 Dec 2026
| Test | Result |
|---|---|
| 300 bundled demo cells | 95.0% agreement: 145 of 150 defective caught, 10 false alarms on 150 good cells |
| Overnight run (demo cells) | 7 h 39 min, 12,588 cells, 0 errors, max 58 C, never throttled, app memory 147 MB at the end |
| Llama self-test | 6 of 6 answers usable, 11-12 s per new advisory, 6.3-7.3 tokens/s |
| No network (`unshare -n`, only `lo`, DOWN) | Llama self-test 6 of 6 and 20 cells inspected, 0 errors |
| Live camera on a laptop screen | good, black core, finger, crack and thick line recognised (hand-picked cells: this shows that the camera path works, it is not an accuracy figure); keyboard and bed gave "No cell in view", covered lens gave "Check by hand" |

The 300 demo cells are a small balanced sample. The accuracy on the large test split is in the main README.

## Measured (300 bundled test cells, x86 PC, INT8)
- Defective-vs-good agreement: 95.0% (Phase 1 app in demo mode with `--smooth 3`: 64.0%)
- 145 of 150 defective cells caught; 10 false alarms on 150 good cells
- Cracks caught: 7 of 16. NOT improved in this version

Position check (`python check_locate.py`): hide the box, then hide random boxes of the same size, and compare the drop in score.

| Defect | Detections | Predicted box hurts the score more than random boxes |
|---|---|---|
| Finger | 92 | 89 |
| Crack | 7 | 6 |
| Thick line | 6 | 6 |

This shows the box marks what the model relied on. It is NOT box accuracy (IoU/mAP); that needs the PVEL-AD box labels.

## Cell-in-view check (trained by `train_cell_gate.py` in the repo root, 28 Dec 2026)
| Test images | Accepted as a cell |
|---|---|
| PVEL-AD test cells with simulated camera effects (1,923) | 98.4% |
| Good cells only (549) | 548 |
| Short-circuited cells (18 that are not fully black) | 7; the others give "Check by hand" |
| Photo folders never trained on (315) | 0 |
| Photos of our own dashboard text, simulated (400) | 0 |

Fully black images (77 of 2,000 test cells) always give "Check by hand", because a dead cell and an empty dark scene look the same. Camera effects are simulated; the real-camera check is a manual test. The dashboard photos were used to compare designs, so that row is not fully independent.

## Not done yet
- Boxes are coarse (32 px steps), one per defect type, and can cover only part of a long crack.
- Llama does not receive the position; the prompt is already close to the 512-token limit.
- With two defects in one cell, Llama may mention only one. The dashboard lists both.
- Camera frames are less reliable than files (see "Known limitations" in the main README): keep the camera straight, steady and free of reflections.
- Next: train a detector on the PVEL-AD boxes and improve crack recall.
