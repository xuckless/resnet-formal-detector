# Dress-code check from a webcam

COSC-4117EL Assignment 3, Group 5. Due Friday Dec 4, 2026, 11:59 PM ET.

The app watches a person sitting at their webcam and says whether their
outfit is acceptable for a business setting. A fine-tuned ResNet-50 is the
main model; a YOLO11n-cls model trained on the same data is included for the
bonus comparison and can be switched to live.

| Class | Examples | Verdict |
|---|---|---|
| `formal` | suit jacket or blazer with a dress shirt | allowed |
| `business_casual` | dress shirt, blouse, polo, plain sweater, cardigan, blazer over a t-shirt, plain solid t-shirt | allowed |
| `casual` | hoodie, graphic t-shirt, sportswear | not allowed |
| `inappropriate` | pajamas, bathrobe, shirtless, undershirt | not allowed |
| `no_person` | empty chair or room | not allowed |

The rule is default-deny: an outfit passes only when
P(formal) + P(business casual) reaches a threshold, chosen on the validation
set so that at most 5% of not-allowed frames get through.

## Getting it running

The code and the trained models (`models/`, about 100 MB) are in this repo,
so a clone is enough to run the app. The dataset is not: `data/` is about
1.7 GB and is only needed to retrain or re-run the evaluation. Ask Ali for
it and put the folder next to the app file.

To run the app:

```
uv venv --python 3.12 .venv
uv pip install -p .venv -r requirements.txt
.venv/bin/python COSC_4117EL_A3_G5_dress_code.py
```

Without `uv`, a normal `python -m venv .venv` and
`pip install -r requirements.txt` works too. Python 3.12 was used.

In the app window:

- `m`, or a click on the top-left button, switches between ResNet and YOLO
- `q` quits

The first run asks for camera permission. If
`models/resnet50_dress_code.pth` is missing, the app trains it first from
`data/splits/`, which takes about 20 minutes on an Apple M2 Pro.

## Layout

| Path | What it is |
|---|---|
| `COSC_4117EL_A3_G5_dress_code.py` | The app: one file in the style of the course sample. Loads the data, trains ResNet-50 by transfer learning (skipped if weights exist), then runs the live webcam check |
| `models/` | Trained ResNet-50, trained YOLO11n-cls, and the pose model used for cropping |
| `tools/` | Everything around the app: data curation, YOLO training, headless evaluation, webcam frame capture |
| `docs/` | Assignment handout and the course sample code |
| `data/` | Raw images, crops, splits, manifests (not in git) |
| `runs/` | Experiment weights, evaluation reports and plots (not in git) |

## How it works

1. A small pre-trained pose model (YOLO11n-pose) finds the person's
   shoulders.
2. The torso, chin to waist, is cropped out of the frame, so the classifier
   looks at the clothes and not the background or the face.
3. The crop is classified by ResNet-50 (or YOLO11n-cls).
4. Predictions are averaged over a few frames so the label does not flicker.
5. The verdict, class, per-class confidence bars and FPS are drawn on screen.

Training is transfer learning from ImageNet weights in two stages: first
only the new 5-way final layer is trained with everything else frozen (as in
the course sample), then all residual blocks are unfrozen and fine-tuned
with small learning rates.

## Dataset

No public formal-versus-casual dataset fit, so we built one:

1. **Scrape.** About 380 image searches (garment x man/woman x setting), with
   the search query as the provisional label: 10,018 images downloaded.
2. **Crop.** The same torso crop the app uses.
3. **Audit.** Near-duplicates are dropped, then CLIP zero-shot scores each
   crop; crops where CLIP strongly disagrees with the query label are set
   aside and not used.
4. **Split.** 70 / 15 / 15 train / val / test, with all images from one
   search query kept in the same split.

| Class | Train | Val | Test |
|---|---|---|---|
| formal | 1020 | 227 | 218 |
| business_casual | 1220 | 280 | 266 |
| casual | 753 | 169 | 186 |
| inappropriate | 969 | 213 | 214 |
| no_person | 424 | 92 | 92 |

Every crop is logged in `data/crops_manifest.csv` with its source URL, the
original image and the crop box.

## Results

Test split, 976 images, thresholds tuned for at most 5% false passes:

| | ResNet-50 | YOLO11n-cls |
|---|---|---|
| Accuracy | 0.875 | 0.839 |
| Macro F1 | 0.885 | 0.848 |
| Bad outfit let through | 4.9% | 4.1% |
| Good outfit rejected | 7.2% | 15.9% |
| Allow threshold | 0.54 | 0.89 |
| Classifier time per crop | 16.8 ms | 6.3 ms |
| Full pipeline speed (M2 Pro) | 26 FPS | 34 FPS |

ResNet size comparison on the same data and budget:

| Model | Bad outfit let through | Good outfit rejected | Macro F1 | Time per crop | Training time |
|---|---|---|---|---|---|
| ResNet-18 | 4.7% | 16.7% | 0.860 | 7.5 ms | 4.4 min |
| ResNet-50 | 4.9% | 7.2% | 0.885 | 15.8 ms | 20.7 min |
| ResNet-101 | 3.9% | 9.5% | 0.896 | 27.4 ms | 36.3 min |

ResNet-50 was chosen: ResNet-101 is no better at the allow / deny decision
and costs nearly twice the time per frame.

Confusion matrices, threshold-sweep plots and the full reports are in
`runs/eval/`.

## Known limitations

- **No real webcam footage was used for training or testing yet.** The
  images are mostly stock photos, so live results will likely be worse than
  the table above. Recording test frames with the capture tool and scoring
  them is the missing measurement.
- **Labels are machine-audited, not hand-checked.** The label is the search
  query, filtered by CLIP, so some wrong labels remain.
- **Business casual is the weakest class** (F1 0.833). Counting a plain
  t-shirt as allowed puts it close to gym tees and undershirts.
- **Western attire only.** Cultural and religious formalwear is not covered
  and will likely be misjudged.
- **YOLO comparison is uneven in size.** YOLO11n-cls is the smallest YOLO
  variant, compared against a mid-size ResNet.
- **Scraped images** have mixed licences; this matters if the report is
  taken further than the course.

## Tooling (in `tools/`, run from the project folder)

```
# build the dataset
.venv/bin/python tools/COSC_4117EL_A3_G5_curate_1_scrape.py --per-query 60
.venv/bin/python tools/COSC_4117EL_A3_G5_curate_2_crop_audit.py
.venv/bin/python tools/COSC_4117EL_A3_G5_curate_3_split.py

# train (writes to runs/)
.venv/bin/python tools/COSC_4117EL_A3_G5_train_resnet.py --arch resnet50 --unfreeze all --epochs-fine 16
.venv/bin/python tools/COSC_4117EL_A3_G5_train_yolo.py

# evaluate without a camera
.venv/bin/python tools/COSC_4117EL_A3_G5_evaluate.py
.venv/bin/python tools/COSC_4117EL_A3_G5_evaluate.py --frames data/frames_test

# test on real webcam footage
.venv/bin/python tools/COSC_4117EL_A3_G5_capture_webcam.py formal
.venv/bin/python tools/COSC_4117EL_A3_G5_evaluate.py --frames data/webcam_test
```

The capture tool takes one of the five class names and saves labelled frames
to `data/webcam_test/<class>/`; press `c` to save a frame, space to toggle
auto-capture, `q` to finish. After each curation step, contact sheets in
`data/review/` show every crop per class for a visual check.

## Still to do

- Live webcam test and webcam test frames from each group member
- PDF report (`COSC_4117EL_A3_G5.pdf`), using the plots and tables in `runs/eval/`
- Demo video uploaded to YouTube, with the link in the report

## Generative AI note

The code and this README were written with the help of Claude (Anthropic),
starting from the course sample. The assignment requires this to be cited in
the code comments and in the report.
