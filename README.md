# Solar-cell EL inspection assistant on Raspberry Pi 5

Arm Bharat AI-SoC Challenge 2026-27, problem statement PS5: *Real-time industrial defect detection and quality control assistant* (theme: Applied AI on SoC).

**Demo video:** https://drive.google.com/file/d/1EX1ci5akcCfGneSNC4i1A7nLsg_3FYG2/view?usp=drivesdk

An edge AI assistant that looks at an electroluminescence (EL) image of a solar cell, decides whether it is defective, names the defect type(s), and produces a health report (fault type, severity, suggested action). Everything runs on-device, CPU-only, on a Raspberry Pi 5 (4 GB, no accelerator). Nothing is sent to a cloud service: inspection and the Llama advisory were run on the Pi with no network available (28 Dec 2026).

It is two pipelines on one board:
- **Pipeline A, vision (ONNX Runtime):** a MobileNetV3-Small model finds the defect types and draws a defect map for the boxes. We compare FP32 with INT8.
- **Pipeline B, advisory (Llama 3.2 1B Instruct on ExecuTorch):** the vision result is turned into a small structured JSON (no pixels). Llama 3.2 1B (SpinQuant INT4, `.pte`) runs through the ExecuTorch `llama_main` runner on the Pi CPU and writes a short Cause / Impact / Action explanation.

Rules, not Llama, decide pass/fail and severity (Low / Medium / High). Llama only explains. If Llama is missing, too slow or its text fails a check (see "AI advisory"), the dashboard falls back to rule-based text and says so.

Built with Llama.

Team: Pragadeesh and teammate, PSG Institute of Technology and Applied Research, Coimbatore.

## Current app: v3 (Phase 2)
`el_inspect_v3/` holds the current app and the model trained in Phase 2. How to run it, the box results and its limits are in `el_inspect_v3/README.md`. `el_inspect_v2/` (Phase 2 app with the Phase 1 model) and `pi_bundle/` (Phase 1) are kept for comparison.

### Phase 2 results
Same 5,336 test cells for both models (1,499 good, 3,837 defective; copies of training cells left out). Brackets are 95% intervals.

| | Phase 1 FP32 | Phase 1 INT8 | Phase 2 FP32 (used) | Phase 2 INT8 |
|---|---|---|---|---|
| Good/defective accuracy | 92.9% (92.2-93.6) | 93.0% (92.3-93.7) | **98.4% (98.0-98.7)** | 97.9% (97.4-98.2) |
| Good cells rejected | 60 | 88 | 36 | 35 |
| Defective cells missed | 318 | 285 | 51 | 79 |
| Crack recall | 47.7% | 35.0% | 78.1% (74.1-81.6) | 79.5% (75.7-82.9) |
| Crack precision | 0.559 | 0.469 | 0.694 | 0.597 |
| With simulated camera effects, accuracy | not measured on this set | not measured on this set | 97.7% | 96.7% |
| Pi 5 inference, 4 threads (median) | 14.8 ms | 11.4 ms | 46.9 ms | 47.5 ms |

- **Why FP32:** for this 640 px model INT8 is not faster on the Pi 5, and it is less accurate.
- **Defect boxes:** mAP50 0.63, mAP30 0.716 over 7 types. Black core, short circuit and dislocation 0.92-1.00, finger 0.69, thick line 0.51, crack 0.33.
- **Cells with no same-grain neighbour in training (3,240):** 98.7% accuracy, 78.4% crack recall.
- **What changed:** 640 px instead of 384 px, more training cells, a defect map trained on the labelled boxes, camera effects in training. They were changed together, so we cannot say how much each one gives.
- **Limits:** this is our own split, not comparable with papers on the official one. We chose 640 px after studying which of these test cells Phase 1 missed, so the test is not fully blind. Cracks shorter than 60 px (of 1024) are still often missed (16 of 45 found), and about 3 in 10 crack reports have no crack label.

### Phase 2 tests on the Raspberry Pi 5 (4 GB)
| Test | Result |
|---|---|
| v3, 295 demo cells | 145 healthy, 150 defective reported, the same counts as on the PC, where 98.3% agree with the labels |
| v3, long run on demo cells | 6 h 43 min, 10,825 cells, no application errors, max 59 C, no throttling; ended when the Pi restarted, most probably a power cut |
| v2, overnight run | 7 h 39 min, 12,588 cells, 0 errors, max 58 C, no throttling |
| v3 with no network (`unshare -n`, only `lo`, DOWN) | 20 cells inspected, no errors. 100-167 ms per cell while Llama was running at the same time |
| v3, live camera on a laptop screen | 6 of 6 hand-picked pictures correct. This shows that the camera path works, it is not an accuracy figure |

## Phase 1 results (measured)
Test split: 5,500 cells never used for training or threshold tuning (4,000 defective from the official PVEL-AD test split + 1,500 defect-free cells).

| | FP32 | INT8 |
|---|---|---|
| Defective-vs-good accuracy (95% CI) | 93.1% (92.4-93.8) | 93.2% (92.5-93.9) |
| Balanced accuracy (test split is 73% defective) | 94.0% | 93.5% |
| AUC | 0.980 | 0.975 |
| False alarms (of 1,500 good) | 60 (4.0%, CI 3.1-5.1) | 88 (5.9%, CI 4.8-7.2) |
| Missed (of 4,000 defective) | 318 (8.0%) | 285 (7.1%) |
| Crack recall (of 491) | 48.7% (CI 44.3-53.1) | 36.5% (CI 32.3-40.8) |
| Thick-line recall (of 257) | 78.2% (CI 72.8-82.8) | 65.0% (CI 59.0-70.6) |
| Model size | 5.83 MB | 1.77 MB |
| Raspberry Pi 5 latency, 4 threads | 14.8 ms (67 FPS) | 11.4 ms (87 FPS) |
| Raspberry Pi 5 latency, 1 thread | 29.3 ms (34 FPS) | 16.0 ms (62 FPS) |
| Process RAM on the Pi | 290 MB | 289 MB |

Latency is model inference only (no camera capture or drawing). Per-class results, the dataset splits and notes are in `results_summary.md`. CIs are Wilson 95% intervals (`report_metrics.py`).

**Overlap between test and training data (checked with `confirm_twins.py`):**
- **Copies:** 159 of the 5,500 test cells (2.9%) are nearly the same image as a train/validation cell. The model gets all 159 right. Without them (5,341 cells) accuracy is **92.9% FP32 / 93.0% INT8**, false alarms 4.0% / 5.9%, crack recall 47.7% / 35.0%. These are the figures to quote.
- **Same crystal grain:** about half of the test cells (2,673) share a grain pattern with a train/validation cell, but their finger lines, smudges and often their labels differ. We believe these are different cells cut from neighbouring wafers of one silicon block. We see no sign that this raises the score: accuracy is 92.5% (INT8) on the matched cells and 93.9% on the rest. The two groups contain different defect mixes, so this comparison is not proof.

**INT8 vs FP32, stated precisely:** INT8 matches FP32 on the pass/fail decision, but it is clearly worse on the hard classes: crack recall drops from 48.7% to 36.5% and thick-line from 78.2% to 65.0%, and the confidence intervals do not overlap. FP32 still runs at 14.8 ms (67 FPS) on the Pi, so speed does not force INT8; Phase 2 reports both and picks per use case.

**Which decision the numbers describe:** the table scores the model's DEFECTIVE output. The app calls a cell defective if that output **or any defect-type output** passes its threshold. On the full test split the app rule gives INT8 93.2% (98 false alarms, 274 missed) and FP32 93.4% (91 false alarms, 273 missed).

Weak spots (be aware): `crack` (F1 0.52 FP32 / 0.41 INT8) and `thick_line` (0.72 / 0.70). The `other` group has only 16 training images, so its scores are not meaningful. `short_circuit` and `dislocation` reach recall 1.0 because these defects are large and obvious in EL (a short-circuited cell is almost completely dark); they are not evidence that the model is perfect.

## AI advisory results (measured on the Pi 5, Llama 3.2 1B Instruct SpinQuant INT4, ExecuTorch, CPU)
| Measure | Value |
|---|---|
| Model file | 1.1 GB `.pte` |
| Model load | about 2.7 s per advisory |
| Prompt size | about 365 to 430 tokens |
| Time to first token | about 3.3 to 4.1 s |
| Generation speed | about 6.1 to 7 tok/s with the full prompt (about 12.9 tok/s with a 13-token prompt) |
| Total per new advisory | about 10 to 12 s (identical findings reuse a cached advisory) |
| Llama peak RAM | about 1.64 GB |
| Vision app running together | 12.9 ms inference, 66.7 FPS pipeline, 183 MB app memory |
| Board | 46 to 52 C, no throttling (`throttled=0x0`), swap not used |

Generation is slower with a longer prompt (12.9 tok/s at 13 prompt tokens, 11.7 at 63, about 7 at 317). We believe the longer context is the cause but did not isolate it. Numbers are from our own runs and logs (`advisory_log.jsonl`).

Limits of the advisor: a 1B model can still write a vague or slightly wrong sentence. We add safeguards (below), but its text is advice for a human, not a measurement. When the classifier says "defective" but names no defect type, Llama can only say the type is unclear and recommend manual inspection.

## How it works
1. **Data**: PVEL-AD (1024x1024 EL cell images, XML boxes). The 12 defect classes are grouped into 7: crack, finger, black_core, thick_line, short_circuit, dislocation, other. Images are resized to 384x384 grayscale (defects are small).
2. **Model**: MobileNetV3-Small, 1-channel input, 8 sigmoid outputs (7 defect groups + "defective"), trained on a laptop CPU.
3. **INT8**: ONNX Runtime static quantisation. Naive INT8 collapsed (AUC 0.98 to about 0.7). A per-layer scan found only the first conv and the first depthwise conv are sensitive; keeping those two in FP32 and using percentile calibration keeps accuracy. INT8 uses its own validation-tuned thresholds.
4. **Health report**: severity from defect type (black_core, short_circuit = High; crack, dislocation, thick_line, other = Medium; finger = Low; 3 or more types raise it one level), plus a suggested action. These are our own engineering rules, not an industry standard.

## AI advisory (pipeline B)
1. `pvel_app.py` builds a findings JSON per defective cell: result, severity, confidence, defect types with a plain meaning and a typical cause from our own table, and the rule-based action. Scope is stated as "whole-cell classification, defect position unknown". The image is never sent to Llama.
2. `advisor.py` builds a Llama 3 chat prompt (system rules, one worked example, the findings) and runs `llama_main` as a subprocess (temperature 0, so the same findings give the same text).
3. The answer must contain Cause, Impact and Action lines. A **number guard** rejects any line that contains a number not present in the findings. Failed lines are replaced by rule text, marked "partly rule-based"; a timeout or missing runner gives full "rule-based" text.
4. Results are cached per (severity, fault types), run latest-first so the dashboard never waits on old cells, and written to `advisory_log.jsonl` with timings.
5. The dashboard shows the advisory, the source badge (llama / llama (cached) / rule-based), the timings and the exact JSON that was sent.

### Set up ExecuTorch + Llama (build on a Linux x86_64 PC, run on the Pi)
We followed the ExecuTorch Raspberry Pi route (release/1.0): on an x86_64 Linux host, clone ExecuTorch and run `examples/raspberry_pi/setup.sh pi5` to cross-compile `llama_main` and `libllama_runner.so` for the Pi 5. With CMake 4.x we needed `CMAKE_POLICY_VERSION_MINIMUM=3.5`. On Debian 13 (trixie) do not apply the GLIBC workaround from the tutorial.

Download the ready-made model from Hugging Face: `executorch-community/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8-ET` (`Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8.pte`, `tokenizer.model`, `params.json`). Put `llama_main`, `libllama_runner.so`, the `.pte` and `tokenizer.model` in `~/executorch-deployment` on the Pi (the app's default `--llama-dir`).

    python llama_selftest.py            # 5 fixed cases through Llama, checks format and guard

### App options
    --llama-dir DIR           folder with llama_main, .pte and tokenizer.model (default ~/executorch-deployment)
    --llama-model PATH        .pte file      --llama-tokenizer PATH
    --llama-timeout SEC       per-advisory limit before falling back (default 120)
    --llama-temperature T     default 0.0
    --llama-wait              pause the loop until each advisory is ready (best for recording a demo)
    --no-llama                rule-based text only

## Reproduce (laptop, Windows or Linux)
Dataset: download PVEL-AD (see "Data" below) and extract so the folder `.../PVELAD/EL2021` has `trainval`, `test`, `othertypes`. Test XMLs come from `test_annotation.rar` (extract to a separate folder).

    python -m venv .venv
    .venv\Scripts\activate            (Linux: source .venv/bin/activate)
    pip install -r requirements.txt

    python prep_pvel.py --root <...>/PVELAD/EL2021 --out data/pvel --test-ann <test_annotation folder>
    python prep_pvel.py --root <...>/PVELAD/EL2021 --out data/pvel_test --test-ann <test_annotation folder> --only-test
    python train_pvel.py --data data/pvel --epochs 12        # ~2.5 h on a laptop CPU
    python eval_pvel.py --data data/pvel_test                # FP32 PyTorch test results
    python export_onnx.py --data data/pvel_test --calib data/pvel
    python quantize_sweep.py --val data/pvel --test data/pvel_test    # builds the INT8 model + thresholds
    python eval_onnx.py --data data/pvel_test --bundle pi_bundle --save-probs   # FP32 vs INT8 on the full test split
    python report_metrics.py --probs models/probs_pvel_int8.npy --thr pi_bundle/thresholds_int8.json
    python report_metrics.py --probs models/probs_pvel_fp32.npy --thr models/pvel_thresholds.json
    python audit_data.py --train data/pvel --test data/pvel_test            # leakage and shortcut checks
    python confirm_twins.py --train data/pvel --test data/pvel_test         # copies and same-grain cells

## Run on the Raspberry Pi 5
Copy the `pi_bundle` folder to the Pi (`scp -r pi_bundle <user>@<pi>:~/`), then on the Pi:

    python3 -m venv --system-site-packages ~/venv
    source ~/venv/bin/activate
    pip install -r requirements-pi.txt
    cd ~/pi_bundle
    python pi_check.py                                              # health, camera and runtime check
    python bench_onnx.py --models pvel_fp32.onnx pvel_int8.onnx --threads 4 --tag pi5
    python pvel_app.py --app --serve 8000 --smooth 3                # dashboard buttons: Camera / Demo cells / Upload image (--smooth: live camera only)
    python pvel_app.py --demo --serve 8000                          # bundled test cells, results page on port 8000
    python pvel_app.py --camera --serve 8000                        # live camera (see the note below)
    bash install_autostart.sh                                       # optional: start the app at every boot (service el-inspect)

Open `http://<pi>.local:8000` on another device to see the live result page.

**Important limitation:** a standard Raspberry Pi camera cannot capture real EL (that needs a near-infrared camera and a forward-biased cell). In `--camera` mode the camera photographs an EL image shown on a screen or print. This demonstrates the edge pipeline, not a real EL capture station.

## Corrections since the Phase 1 submission
- **Smoothing bug (fixed).** In Phase 1, `--smooth 3` (used by the run command and the autostart service) averaged scores across *different* demo cells and uploads. Replaying the app's demo order on the 300 bundled cells: 61-64% agreement with the bug, 95.3% without. Smoothing now applies to consecutive live-camera frames only. The published accuracy tables were never affected (they come from `eval_pvel.py` / `eval_onnx.py`), but the dashboard's "agrees with truth" counter was, so do not quote Phase 1 dashboard figures.
- **INT8 wording.** "INT8 keeps accuracy" was true for pass/fail only; see the per-class lines above.
- **Evaluation vs app rule.** The tables score one output; the app combines all outputs (see above).
- **Data preparation.** `prep_pvel.py` used to label an official test image with no XML as defect-free. It now skips it (our Phase 1 split had none: all 4,000 sampled images had XML, so the numbers do not change).
- **Checks added.** `confirm_twins.py` looks for copies and same-grain cells across the splits (see above). `audit_data.py` checks for a "source shortcut" (good and defective cells come from different PVEL-AD folders): simple image statistics separate good from finger-only cells only weakly (AUC 0.63 on 3,000 test cells, chance is 0.5), so we found no strong shortcut. Its fingerprint-based duplicate count is only a rough first pass and must not be quoted.

## Known limitations
These describe the Phase 1 model unless v3 is named.
- Crack boxes are the least exact ones (AP50 0.33 in v3).
- Photographs are harder than files. On about 1,000 test cells (INT8, app rule, near-black cells left out): original files 92.5% correct, simulated straight-on photo 87.5%. With strong simulated tilt, glare and blur (about 1,900 cells): 76.5%.
- One train/validation/test split and one training run; no cross-validation yet. We give confidence intervals instead of a single number.
- Defect-free test cells come from a different PVEL-AD folder than the defective ones (the official test split has no good cells).
- The no-network test covered inspection and Llama. The dashboard needs a local network to be opened from another device (no internet), and the camera was not part of that test.
- The camera shows an EL image on a screen. The Phase 1 app calls other scenes defective; v2 and v3 answer "No cell in view", and v3 asks to adjust the camera when the cell is cut off, too small or blurred.
- INT8 misses some defects (about 7% of defective cells in the test split).
- The 1B advisor can be vague or occasionally wrong; the dashboard labels its source and keeps the rule-based action beside it.
- Only 4 GB RAM: Llama needs about 1.6 GB while running, which fits next to the vision app (swap stayed at 0 in our tests).

## Files
- `el_inspect_v3/`: the current app
- `prep_v2.py`, `train_v2.py`, `export_v2.py`: Phase 2 data set, training, ONNX export and INT8
- `eval_v2.py`, `eval_boxes.py`: Phase 2 test results and box scores (`models/v2/test_results.json`, `test_boxes_result.json`)
- `train_cell_finder.py`: trains the network that finds the cell in the camera frame
- `make_extras_v3.py`: builds the v3 demo cells and background photos from your own copy of the data
- `el_inspect_v2/`: the earlier Phase 2 app with the Phase 1 model
- `train_cell_gate.py`: trains the "No cell in view" check used by v2
- `prep_pvel.py`, `train_pvel.py`, `eval_pvel.py`: data preparation, training, evaluation (PyTorch)
- `export_onnx.py`, `quantize_sweep.py`, `eval_onnx.py`, `bench_onnx.py`: ONNX export, INT8 quantisation, evaluation, benchmark
- `pvel_app.py`: the inspection assistant (health report, results page)
- `advisor.py`: pipeline B, Llama 3.2 1B on ExecuTorch (prompt, runner, number guard, fallback, log)
- `llama_selftest.py`: runs 5 fixed cases through the advisor on the Pi
- `install_autostart.sh`: systemd service so the app starts at boot
- `pi_check.py`: Pi health / camera / runtime check
- `audit_data.py`: near-duplicate and source-shortcut checks on the prepared splits
- `report_metrics.py`: confidence intervals, balanced accuracy, confusion matrices, app-rule figures (needs `eval_onnx.py --save-probs`)
- `confirm_twins.py`: finds copies and same-grain cells between test and train/val, with accuracy per group
- `pi_bundle/`: models, thresholds and sample for the Pi
- `results_summary.md`: all measured numbers
- Earlier experiments (not part of the final system): `train_el.py`, `train_el_mixed.py`, `eval_el_external.py`, `build_demo_pairs.py`, `prep_rgb.py`, `train_rgb.py` (ELPV / Roboflow / Mendeley EL tests and an RGB fault classifier we dropped)

## Data and credits
- PVEL-AD: B. Su, Z. Zhou, H. Chen, "PVEL-AD: A Large-Scale Open-World Dataset for Photovoltaic Cell Anomaly Detection", IEEE Transactions on Industrial Informatics, 2023, DOI 10.1109/TII.2022.3162846. Check the dataset's own terms before reuse. **The dataset and the demo cells made from it are not included in this repository.** Request PVEL-AD from its authors (https://github.com/binyisu/PVEL-AD). Without demo cells the camera and "Upload image" still work; "Demo cells" does not. A few example pictures in `report_figs/` illustrate the defect types.
- MobileNetV3: A. Howard et al., "Searching for MobileNetV3", ICCV 2019. Pretrained ImageNet weights from torchvision.
- ONNX Runtime and PyTorch are used under their own licences.
- **Built with Llama.** Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved. We use the community ExecuTorch export `executorch-community/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8-ET` and the ExecuTorch runtime (see their own licences).
