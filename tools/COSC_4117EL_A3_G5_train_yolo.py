# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 (bonus) - train a YOLO classifier on the same data.

Fine-tunes Ultralytics YOLO11n-cls (ImageNet pre-trained) on exactly the
same train / val folders as the ResNet, so the two can be compared fairly
in COSC_4117EL_A3_G5_evaluate.py and switched between live in COSC_4117EL_A3_G5_webcam_app.py.

Usage: python COSC_4117EL_A3_G5_train_yolo.py [--epochs 16]

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import argparse
import json
import shutil
import time

from ultralytics import YOLO

from COSC_4117EL_A3_G5_common import RUNS, SPLITS, YOLO_CLS_WEIGHTS, pick_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--weights", default=str(YOLO_CLS_WEIGHTS))
    args = parser.parse_args()

    start = time.time()
    model = YOLO(args.weights)
    model.train(data=str(SPLITS), epochs=args.epochs, imgsz=224, batch=32,
                device=str(pick_device()), project=str(RUNS), name="yolo_train",
                exist_ok=True, workers=4, verbose=False)
    minutes = (time.time() - start) / 60

    out_dir = RUNS / "yolo"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(RUNS / "yolo_train" / "weights" / "best.pt", out_dir / "best.pt")
    with open(out_dir / "history.json", "w") as handle:
        json.dump({"minutes": minutes, "epochs": args.epochs, "weights": args.weights}, handle)
    print(f"done in {minutes:.1f} min; weights at {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
