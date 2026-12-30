# EL Inspect v3: new model with defect boxes

v3 = the v2 app with the model trained in Phase 2 (`train_v2.py`). The `el_inspect_v2` folder is unchanged and stays as the fallback.

## Run on the Raspberry Pi 5
    sudo systemctl stop el-inspect
    cd ~/el_inspect_v3
    ~/venv/bin/python pvel_app.py --app --serve 8000 --smooth 3
When happy with it: `bash install_autostart.sh` points the autostart service here (the old service file is saved in the home folder first).

## What changed from v2
| Part | v2 | v3 |
|---|---|---|
| Model | MobileNetV3-Small, 384 px, INT8 | MobileNetV3-Small + defect map, 640 px, FP32 |
| Boxes | one rough box per type, from the heatmap | one box per defect spot, from a map trained on the labelled boxes |
| Training images | plain | half of them with camera effects |
| Black core severity | Medium under 25% dead area, otherwise High | always High |
| Demo cells | 300 | 295 (5 copies of other cells left out), at 640 px |

FP32 is used because INT8 is not faster for this model on the Pi 5 (median 46.9 ms and 47.5 ms, 40 cells) and is less accurate.
Only the cell-in-view check still uses the small Phase 1 network (`cell_gate_net.onnx`), on camera frames and uploads.

## Camera: the cell is found and straightened
`cell_finder.py` marks the four corners of the cell in the whole camera frame, warps the cell to the position it has in the training images,
and refuses frames where the cell is cut off, too small or blurred ("ADJUST CAMERA", with what to do). Trained by `train_cell_finder.py` on
generated camera frames made from validation cells. The camera exposure is lowered in steps when the cell is
overexposed, and scores are averaged (`--smooth`) only while the same cell is in view. Switch off with `--no-finder`.

Simulated camera frames of the 295 demo cells (random tilt with 8 degrees spread, distance, background, light and blur):

| | Without the finder | With the finder |
|---|---|---|
| Frames judged | 231 | 272 |
| Wrong good/defective verdict | 66 | 4 |
| "Other" reported or type unclear | 62 | 0 |

These frames are simulated. Real camera results come from the manual test on the Pi. Test pictures: `camera_test_v3/OPEN_ME.html` (F11, arrow keys).

## Results on 5,336 test cells (1,499 good, 3,837 defective), our own split
| | Phase 1 INT8 | v3 FP32 |
|---|---|---|
| Good/defective accuracy (95% interval) | 93.0% (92.3-93.7) | 98.4% (98.0-98.7) |
| Defective cells missed | 285 | 51 |
| Good cells rejected | 88 | 36 |
| Crack recall | 35.0% | 78.1% (74.1-81.6) |
| Crack precision | 0.469 | 0.694 |

With simulated camera effects the accuracy is 97.7%. On the 3,240 cells with no same-grain neighbour in training it is 98.7%.

### Boxes (`eval_boxes.py`)
| Type | Labels | AP50 | AP30 | Located, when the type is reported |
|---|---|---|---|---|
| Crack | 571 | 0.326 | 0.571 | 334 of 370 |
| Finger | 4,468 | 0.691 | 0.803 | 2,317 of 2,345 |
| Black core | 733 | 0.960 | 0.972 | 713 of 714 |
| Thick line | 326 | 0.510 | 0.694 | 218 of 225 |
| Short circuit | 244 | 1.000 | 1.000 | 244 of 244 |
| Dislocation | 449 | 0.922 | 0.969 | 143 of 144 |
| Other | 4 | 0.000 | 0.000 | none reported |

mAP50 is 0.63 over all 7 types, including "other", which has only 4 labels. AP50 = the box overlaps the label by IoU 0.5 or more. "Located" = at least one box overlaps a label by IoU 0.3 or more.

## Limits
- Cracks shorter than 60 px (of 1024) are still often missed: 16 of 45 found. Long cracks may be split into two boxes.
- About 3 in 10 crack reports have no crack label in the data set.
- 640 px was chosen after studying which of these test cells Phase 1 missed, so the test is not fully blind.
- Not comparable with papers that use the official PVEL-AD split.
- A Pi camera photographs a picture of an EL image. It cannot capture real EL.
