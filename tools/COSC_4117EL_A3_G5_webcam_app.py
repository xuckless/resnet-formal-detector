# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - real-time dress-code check from a webcam.

Per frame:
  1. a YOLO pose model finds the person and their shoulders
  2. the torso (chin to waist) is cropped out of the frame
  3. the selected classifier (ResNet or YOLO-cls) scores the crop
  4. scores are smoothed over time so the label does not flicker
  5. the outfit passes only if P(formal) + P(business casual) is above the
     threshold chosen by COSC_4117EL_A3_G5_evaluate.py (default-deny)

Controls: click the on-screen button or press 'm' to switch between the
ResNet and the YOLO classifier, 's' to save a screenshot, 'q' to quit.

Headless test (no camera, no window): give a video file or a folder of
images and --headless; an annotated video is written to runs/demo/.

Usage: python COSC_4117EL_A3_G5_webcam_app.py
       python COSC_4117EL_A3_G5_webcam_app.py --source clip.mp4 --headless

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from COSC_4117EL_A3_G5_classifiers import (ResNetClassifier, YoloClassifier, allowed_probability,
                         load_threshold)
from COSC_4117EL_A3_G5_common import (CLASSES, POSE_WEIGHTS, RUNS, center_square,
                                      find_torso, pick_device)

WINDOW = "Dress-code check"
SMOOTHING = 0.25                      # weight of the newest frame in the running average
GREEN, RED, WHITE, DARK = (80, 200, 80), (60, 60, 230), (255, 255, 255), (30, 30, 30)
BUTTON = (10, 10, 250, 50)            # x1, y1, x2, y2 of the switch-model button
FONT = cv2.FONT_HERSHEY_SIMPLEX
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


class FrameSource:
    """Frames from a webcam index, a video file, or a folder of images."""

    def __init__(self, source):
        self.images, self.capture = None, None
        path = Path(str(source))
        if path.is_dir():
            self.images = sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_TYPES)
            self.is_camera = False
        else:
            self.is_camera = str(source).isdigit()
            self.capture = cv2.VideoCapture(int(source) if self.is_camera else str(source))
            if not self.capture.isOpened():
                raise SystemExit(f"could not open video source {source!r}")

    def read(self):
        if self.images is not None:
            if not self.images:
                return None
            return cv2.imread(str(self.images.pop(0)))
        ok, frame = self.capture.read()
        return frame if ok else None

    def release(self):
        if self.capture is not None:
            self.capture.release()


def draw_overlay(frame, torso, probs, passed, model_name, threshold, fps):
    """Draw the torso box, verdict banner, class bars, button and FPS."""
    height, width = frame.shape[:2]
    colour = GREEN if passed else RED
    top = int(np.argmax(probs))

    if torso is not None:
        x1, y1, x2, y2 = torso
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 3)

    # Verdict banner along the bottom.
    cv2.rectangle(frame, (0, height - 60), (width, height), colour, -1)
    verdict = "ALLOWED" if passed else "NOT ALLOWED"
    text = f"{verdict}  |  {CLASSES[top].replace('_', ' ')}  {probs[top] * 100:.0f}%"
    cv2.putText(frame, text, (15, height - 20), FONT, 0.9, WHITE, 2, cv2.LINE_AA)

    # One confidence bar per class, top right.
    panel_x, bar_w = width - 290, 130
    cv2.rectangle(frame, (panel_x - 10, 5), (width - 5, 35 + 26 * len(CLASSES) + 28), DARK, -1)
    for i, cls in enumerate(CLASSES):
        y = 30 + 26 * i
        cv2.putText(frame, cls.replace("_", " "), (panel_x, y), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (panel_x + 125, y - 12), (panel_x + 125 + bar_w, y + 2), (90, 90, 90), 1)
        bar_colour = GREEN if cls in ("formal", "business_casual") else RED
        cv2.rectangle(frame, (panel_x + 125, y - 12),
                      (panel_x + 125 + int(bar_w * probs[i]), y + 2), bar_colour, -1)
    cv2.putText(frame, f"P(allowed) {allowed_probability(probs):.2f}  need {threshold:.2f}",
                (panel_x, 30 + 26 * len(CLASSES) + 8), FONT, 0.45, WHITE, 1, cv2.LINE_AA)

    # Switch-model button, top left.
    bx1, by1, bx2, by2 = BUTTON
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), DARK, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), WHITE, 1)
    cv2.putText(frame, f"[M] {model_name}", (bx1 + 10, by2 - 13), FONT, 0.6, WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.0f} FPS", (bx1, by2 + 25), FONT, 0.6, WHITE, 2, cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="webcam index, video file or image folder")
    parser.add_argument("--headless", action="store_true", help="no window; write an annotated video")
    parser.add_argument("--model", default="resnet", choices=["resnet", "yolo"])
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    device = pick_device()
    pose = YOLO(str(POSE_WEIGHTS))
    models = {}
    if (RUNS / "resnet" / "best.pth").exists():
        models["resnet"] = ResNetClassifier(device=device)
    if (RUNS / "yolo" / "best.pt").exists():
        models["yolo"] = YoloClassifier(device=device)
    if not models:
        raise SystemExit("no trained weights found in runs/ - train a model first")
    keys = list(models)
    thresholds = {key: load_threshold(key) for key in keys}
    state = {"active": args.model if args.model in models else keys[0], "probs": None}

    def switch_model():
        state["active"] = keys[(keys.index(state["active"]) + 1) % len(keys)]
        state["probs"] = None  # do not mix the two models' scores

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and BUTTON[0] <= x <= BUTTON[2] and BUTTON[1] <= y <= BUTTON[3]:
            switch_model()

    source = FrameSource(args.source)
    writer, out_path, out_size = None, None, None
    if args.headless:
        (RUNS / "demo").mkdir(parents=True, exist_ok=True)
        out_path = RUNS / "demo" / f"headless_{state['active']}.mp4"
    else:
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, on_mouse)

    fps, frame_count, verdicts = 0.0, 0, {}
    while True:
        started = time.perf_counter()
        frame = source.read()
        if frame is None:
            break
        if source.is_camera:
            frame = cv2.flip(frame, 1)  # mirror view feels natural on a webcam

        classifier = models[state["active"]]
        threshold = thresholds[state["active"]]
        torso, _ = find_torso(pose, frame, device=device)
        x1, y1, x2, y2 = torso if torso else center_square(frame)
        probs = classifier.predict(frame[y1:y2, x1:x2])

        # Running average over time; a still-image folder gets no smoothing.
        if state["probs"] is None or source.images is not None:
            state["probs"] = probs
        else:
            state["probs"] = SMOOTHING * probs + (1 - SMOOTHING) * state["probs"]
        smooth = state["probs"]
        passed = bool(allowed_probability(smooth) >= threshold)

        elapsed = time.perf_counter() - started
        fps = 1 / elapsed if fps == 0 else 0.9 * fps + 0.1 / elapsed
        draw_overlay(frame, torso, smooth, passed, classifier.name, threshold, fps)

        frame_count += 1
        label = CLASSES[int(np.argmax(smooth))]
        verdicts[label] = verdicts.get(label, 0) + 1

        if args.headless:
            if writer is None:
                out_size = (frame.shape[1], frame.shape[0])
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15, out_size)
            # Images in a folder can differ in size; a video needs one size.
            writer.write(cv2.resize(frame, out_size))
        else:
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                switch_model()
            if key == ord("s"):
                (RUNS / "demo").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(RUNS / "demo" / f"shot_{int(time.time())}.jpg"), frame)
        if args.max_frames and frame_count >= args.max_frames:
            break

    source.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"{frame_count} frames, last smoothed speed {fps:.1f} FPS, top-class counts: {verdicts}")
    if out_path:
        print(f"annotated video: {out_path}")


if __name__ == "__main__":
    main()
