# Dress-code check from a webcam (COSC-4117EL Assignment 3, Group 5)

Classifies the outfit of the person in front of a webcam as `formal`,
`business_casual`, `casual`, `inappropriate` or `no_person`, and allows only
the first two. A fine-tuned ResNet-50 is the main model; a YOLO11n-cls model
trained on the same data is included for comparison and can be switched to
live.

## Layout

| Path | What it is |
|---|---|
| `COSC_4117EL_A3_G5_dress_code.py` | **The app.** One file in the style of the course sample: load data, train ResNet-50 by transfer learning (skipped if weights exist), then the live webcam check |
| `models/` | Trained ResNet-50, trained YOLO11n-cls, and the pose model used for cropping (not in git) |
| `tools/` | Everything around the app: data curation, YOLO training, headless evaluation, webcam frame capture |
| `docs/` | Assignment handout and the course sample code |
| `data/` | Raw images, crops, splits, manifests (not in git) |
| `runs/` | Experiment weights, evaluation reports and plots (not in git) |

## Run the app

```
uv venv --python 3.12 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python COSC_4117EL_A3_G5_dress_code.py
```

Press `m` (or click the top-left button) to switch between ResNet and YOLO,
and `q` to quit. If `models/resnet50_dress_code.pth` is missing, the app
trains it first from `data/splits/` (about 20 minutes on an Apple M2 Pro).

## Tooling (in `tools/`, run from the project folder)

```
.venv/bin/python tools/COSC_4117EL_A3_G5_curate_1_scrape.py --per-query 60   # download images
.venv/bin/python tools/COSC_4117EL_A3_G5_curate_2_crop_audit.py              # torso crop + label audit
.venv/bin/python tools/COSC_4117EL_A3_G5_curate_3_split.py                   # train / val / test split

.venv/bin/python tools/COSC_4117EL_A3_G5_train_resnet.py --arch resnet50 --unfreeze all --epochs-fine 16
.venv/bin/python tools/COSC_4117EL_A3_G5_train_yolo.py

.venv/bin/python tools/COSC_4117EL_A3_G5_evaluate.py                             # test split
.venv/bin/python tools/COSC_4117EL_A3_G5_evaluate.py --frames data/frames_test   # full pipeline, headless
.venv/bin/python tools/COSC_4117EL_A3_G5_capture_webcam.py formal                # record webcam test frames
.venv/bin/python tools/COSC_4117EL_A3_G5_evaluate.py --frames data/webcam_test   # score them
```

Generative AI note: the code and this file were written with the help of
Claude (Anthropic).
