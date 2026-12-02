# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - headless evaluation of ResNet and YOLO.

No camera or window needed. For each trained model it:
  1. picks the allow threshold on the VALIDATION split: the lowest threshold
     whose false-pass rate (a casual / inappropriate / empty frame being let
     through) stays under --max-false-pass
  2. reports on the TEST split: accuracy, per-class precision / recall / F1,
     macro-F1, confusion matrix, and the allow / deny error rates
  3. times the classifier to estimate frames per second

With --frames DIR it instead runs the full live pipeline (pose model ->
torso crop -> classifier) on raw un-cropped pictures stored as
DIR/<class>/*.jpg, e.g. frames saved with COSC_4117EL_A3_G5_capture_webcam.py. This is the
closest thing to webcam testing that can run without a webcam.

Outputs go to runs/eval/ (JSON, PNG plots, a Markdown comparison table) and
the chosen thresholds to runs/policy.json, which the webcam app reads.

Usage: python COSC_4117EL_A3_G5_evaluate.py [--frames data/webcam_test] [--max-false-pass 0.05]

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # draw to files, never open a window
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from ultralytics import YOLO

from COSC_4117EL_A3_G5_classifiers import (POLICY_FILE, ResNetClassifier, YoloClassifier,
                         allowed_probability, load_threshold)
from COSC_4117EL_A3_G5_common import (ALLOWED_IDX, CLASSES, POSE_WEIGHTS, RUNS, SPLITS,
                                      center_square, find_torso, pick_device)

OUT = RUNS / "eval"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def list_images(root):
    """Return [(path, label_index)] for an image folder laid out as root/<class>/."""
    items = []
    for index, cls in enumerate(CLASSES):
        folder = Path(root) / cls
        if folder.exists():
            items += [(p, index) for p in sorted(folder.iterdir())
                      if p.suffix.lower() in IMAGE_TYPES]
    return items


def predict_crops(classifier, items):
    """Classify ready-made torso crops. Returns (probabilities, labels)."""
    probs = [classifier.predict(cv2.imread(str(path))) for path, _ in items]
    return np.array(probs), np.array([label for _, label in items])


def predict_frames(classifier, pose, items, device):
    """Full pipeline on raw frames: find the torso, crop it, classify it."""
    probs = []
    for path, _ in items:
        frame = cv2.imread(str(path))
        torso, _ = find_torso(pose, frame, device=device)
        x1, y1, x2, y2 = torso if torso else center_square(frame)
        probs.append(classifier.predict(frame[y1:y2, x1:x2]))
    return np.array(probs), np.array([label for _, label in items])


def allow_errors(probs, labels, threshold):
    """False-pass and false-reject rates of the allow / deny rule."""
    passed = allowed_probability(probs) >= threshold
    should_pass = np.isin(labels, ALLOWED_IDX)
    false_pass = (passed & ~should_pass).sum() / max(1, (~should_pass).sum())
    false_reject = (~passed & should_pass).sum() / max(1, should_pass.sum())
    return float(false_pass), float(false_reject)


def choose_threshold(probs, labels, max_false_pass):
    """Lowest threshold that keeps the false-pass rate within budget."""
    grid = np.round(np.arange(0.50, 0.995, 0.01), 2)
    sweep = [(float(t), *allow_errors(probs, labels, t)) for t in grid]
    for threshold, false_pass, _ in sweep:
        if false_pass <= max_false_pass:
            return threshold, sweep
    return float(grid[-1]), sweep


def time_classifier(classifier, sample_path, repeats=60):
    """Median milliseconds per crop, after a short warm-up."""
    crop = cv2.imread(str(sample_path))
    for _ in range(5):
        classifier.predict(crop)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        classifier.predict(crop)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def plot_confusion(matrix, title, path):
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            colour = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            axis.text(j, i, int(matrix[i, j]), ha="center", va="center", color=colour)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_sweep(sweep, chosen, title, path):
    thresholds, false_pass, false_reject = zip(*sweep)
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(thresholds, false_pass, label="false pass (bad outfit allowed)")
    axis.plot(thresholds, false_reject, label="false reject (good outfit denied)")
    axis.axvline(chosen, color="grey", linestyle="--", label=f"chosen = {chosen:.2f}")
    axis.set_xlabel("allow threshold on P(formal) + P(business casual)")
    axis.set_ylabel("rate on validation split")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def summarise(probs, labels, threshold):
    """All the numbers reported for one model on one set of pictures."""
    predictions = probs.argmax(1)
    false_pass, false_reject = allow_errors(probs, labels, threshold)
    return {
        "images": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "threshold": threshold,
        "false_pass_rate": false_pass,
        "false_reject_rate": false_reject,
        "per_class": classification_report(
            labels, predictions, labels=list(range(len(CLASSES))),
            target_names=CLASSES, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(
            labels, predictions, labels=list(range(len(CLASSES)))).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", default=None,
                        help="folder of raw frames (DIR/<class>/*.jpg) for a full-pipeline test")
    parser.add_argument("--max-false-pass", type=float, default=0.05)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    classifiers = {}
    if (RUNS / "resnet" / "best.pth").exists():
        classifiers["resnet"] = ResNetClassifier(device=device)
    if (RUNS / "yolo" / "best.pt").exists():
        classifiers["yolo"] = YoloClassifier(device=device)
    if not classifiers:
        raise SystemExit("no trained weights found in runs/ - train a model first")

    policy = json.loads(POLICY_FILE.read_text()) if POLICY_FILE.exists() else {}
    reports = {}

    if args.frames:
        # Full pipeline on raw frames, using the thresholds already chosen.
        pose = YOLO(str(POSE_WEIGHTS))
        items = list_images(args.frames)
        tag = Path(args.frames).name
        for key, classifier in classifiers.items():
            probs, labels = predict_frames(classifier, pose, items, device)
            reports[key] = summarise(probs, labels, load_threshold(key))
            plot_confusion(np.array(reports[key]["confusion"]),
                           f"{classifier.name} - {tag} (full pipeline)",
                           OUT / f"{key}_{tag}_confusion.png")
    else:
        val_items = list_images(SPLITS / "val")
        test_items = list_images(SPLITS / "test")
        tag = "test"
        for key, classifier in classifiers.items():
            val_probs, val_labels = predict_crops(classifier, val_items)
            threshold, sweep = choose_threshold(val_probs, val_labels, args.max_false_pass)
            policy[key] = {"threshold": threshold, "max_false_pass": args.max_false_pass}
            plot_sweep(sweep, threshold, f"{classifier.name} - threshold sweep",
                       OUT / f"{key}_threshold_sweep.png")

            test_probs, test_labels = predict_crops(classifier, test_items)
            reports[key] = summarise(test_probs, test_labels, threshold)
            reports[key]["ms_per_crop"] = time_classifier(classifier, test_items[0][0])
            reports[key]["classifier_fps"] = 1000 / reports[key]["ms_per_crop"]
            plot_confusion(np.array(reports[key]["confusion"]),
                           f"{classifier.name} - test split", OUT / f"{key}_test_confusion.png")
        POLICY_FILE.write_text(json.dumps(policy, indent=2))

    (OUT / f"report_{tag}.json").write_text(json.dumps(reports, indent=2))

    # Markdown comparison table for the written report.
    lines = [f"| metric ({tag}) | " + " | ".join(classifiers[k].name for k in reports) + " |",
             "|---|" + "---|" * len(reports)]
    rows = [("images", "images", "{:d}"), ("accuracy", "accuracy", "{:.3f}"),
            ("macro F1", "macro_f1", "{:.3f}"), ("allow threshold", "threshold", "{:.2f}"),
            ("false-pass rate", "false_pass_rate", "{:.3f}"),
            ("false-reject rate", "false_reject_rate", "{:.3f}"),
            ("ms per crop", "ms_per_crop", "{:.1f}"),
            ("classifier FPS", "classifier_fps", "{:.0f}")]
    for title, field, fmt in rows:
        if all(field in reports[k] for k in reports):
            lines.append(f"| {title} | " + " | ".join(fmt.format(reports[k][field]) for k in reports) + " |")
    for cls in CLASSES:
        lines.append(f"| F1 {cls} | " + " | ".join(
            f"{reports[k]['per_class'][cls]['f1-score']:.3f}" for k in reports) + " |")
    table = "\n".join(lines)
    (OUT / f"comparison_{tag}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
