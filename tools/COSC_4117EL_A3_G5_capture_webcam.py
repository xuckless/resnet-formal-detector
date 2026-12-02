# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - record labelled webcam frames for testing.

Based on collect_data() in the course sample CNN_ResNet_Sample.py. Saves
raw, un-cropped frames to data/webcam_test/<label>/ so that
`python COSC_4117EL_A3_G5_evaluate.py --frames data/webcam_test` can measure how the models
do on real webcam footage. These frames are never used for training.

Hold a pose / outfit and press 'c' to save one frame, or press SPACE to
toggle auto-capture (one frame every half second). Press 'q' to finish.

Usage: python COSC_4117EL_A3_G5_capture_webcam.py formal
       (labels: formal, business_casual, casual, inappropriate, no_person)

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import argparse
import time

import cv2

from COSC_4117EL_A3_G5_common import CLASSES, DATA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=CLASSES)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    folder = DATA / "webcam_test" / args.label
    folder.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(args.camera)
    auto, last_saved, count = False, 0.0, len(list(folder.glob("*.jpg")))

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            auto = not auto
        due = auto and time.time() - last_saved > 0.5
        if key == ord("c") or due:
            cv2.imwrite(str(folder / f"{args.label}_{int(time.time() * 1000)}.jpg"), frame)
            last_saved = time.time()
            count += 1

        preview = cv2.flip(frame, 1)
        status = f"{args.label}: {count} saved   auto {'ON' if auto else 'off'}   c=save space=auto q=quit"
        cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Capture test frames", preview)

    capture.release()
    cv2.destroyAllWindows()
    print(f"{count} frames in {folder}")


if __name__ == "__main__":
    main()
