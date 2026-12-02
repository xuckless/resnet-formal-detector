# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - data curation step 2: crop, de-duplicate, audit.

For every raw image:
  1. Find the largest person with a YOLO pose model and cut out the torso
     (same crop function the webcam app uses). Images where no usable torso
     is found are dropped. For the no_person class the rule is reversed:
     images that DO contain a person are dropped.
  2. Drop near-duplicates with a perceptual hash.
  3. Score the crop with CLIP zero-shot against a text description of each
     class. A crop is kept for training only when CLIP does not strongly
     disagree with the label that came from the search query.

Output: data/crops/<class>/*.jpg and data/crops_manifest.csv, which keeps
the raw file, the person box and the torso box for every crop (so the data
can be re-cropped later, e.g. for a virtual try-on model).

Usage: python COSC_4117EL_A3_G5_curate_2_crop_audit.py [--source web_manifest.csv]

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import argparse
import csv

import cv2
import imagehash
import open_clip
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from COSC_4117EL_A3_G5_common import (CLASSES, CLIP_PROMPTS, CROPS, DATA, POSE_WEIGHTS,
                                      RAW, center_square, find_torso, pick_device)

OUT_MANIFEST = DATA / "crops_manifest.csv"
FIELDS = ["crop", "label", "keep", "raw_file", "source", "query", "image_url",
          "person_box", "torso_box", "clip_top", "clip_p_label", "clip_p_top"]
CROP_LONG_SIDE = 384
KEEP_MIN_P = 0.30       # keep if CLIP gives the query label at least this much
HASH_DISTANCE = 4       # perceptual-hash distance counted as a duplicate


class ClipJudge:
    """Zero-shot CLIP scorer: image -> probability for each of our classes."""

    def __init__(self, device):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.model = self.model.to(device).eval()
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        prompts, owners = [], []
        for index, cls in enumerate(CLASSES):
            for prompt in CLIP_PROMPTS[cls]:
                prompts.append(prompt)
                owners.append(index)
        self.owners = torch.tensor(owners, device=device)
        with torch.no_grad():
            text = self.model.encode_text(tokenizer(prompts).to(device))
            self.text = text / text.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def score(self, pil_image):
        image = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        feature = self.model.encode_image(image)
        feature = feature / feature.norm(dim=-1, keepdim=True)
        prompt_probs = (100.0 * feature @ self.text.T).softmax(dim=-1)[0]
        class_probs = torch.zeros(len(CLASSES), device=self.device)
        class_probs.index_add_(0, self.owners, prompt_probs)
        return class_probs.cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="web_manifest.csv",
                        help="manifest inside data/raw listing file,class,query,image_url")
    args = parser.parse_args()

    device = pick_device()
    pose = YOLO(str(POSE_WEIGHTS))
    judge = ClipJudge(device)

    with open(RAW / args.source) as handle:
        rows = list(csv.DictReader(handle))

    # Resume: skip raw files already processed, and reload their hashes.
    done, hashes = set(), []
    if OUT_MANIFEST.exists():
        with open(OUT_MANIFEST) as handle:
            for row in csv.DictReader(handle):
                done.add(row["raw_file"])
                if (DATA / row["crop"]).exists():
                    hashes.append(imagehash.phash(Image.open(DATA / row["crop"])))
    write_header = not OUT_MANIFEST.exists()

    stats = {"no_torso": 0, "person_in_empty": 0, "duplicate": 0, "kept": 0, "review": 0}
    with open(OUT_MANIFEST, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()

        for row in tqdm(rows, mininterval=10):
            if row["file"] in done:
                continue
            label = row["class"]
            frame = cv2.imread(str(RAW / row["file"]))
            if frame is None:
                continue

            torso, person = find_torso(pose, frame, device=device)
            if label == "no_person":
                if person is not None:
                    stats["person_in_empty"] += 1
                    continue
                torso = center_square(frame)
            elif torso is None:
                stats["no_torso"] += 1
                continue

            x1, y1, x2, y2 = torso
            crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(crop)
            pil.thumbnail((CROP_LONG_SIDE, CROP_LONG_SIDE))

            fingerprint = imagehash.phash(pil)
            if any(fingerprint - other <= HASH_DISTANCE for other in hashes):
                stats["duplicate"] += 1
                continue
            hashes.append(fingerprint)

            probs = judge.score(pil)
            top = max(range(len(CLASSES)), key=lambda i: probs[i])
            p_label = probs[CLASSES.index(label)]
            keep = CLASSES[top] == label or p_label >= KEEP_MIN_P
            stats["kept" if keep else "review"] += 1

            folder = CROPS / label
            folder.mkdir(parents=True, exist_ok=True)
            crop_path = folder / (row["file"].split("/")[-1])
            pil.save(crop_path, quality=92)
            writer.writerow({
                "crop": str(crop_path.relative_to(DATA)), "label": label,
                "keep": int(keep), "raw_file": row["file"],
                "source": args.source.replace("_manifest.csv", ""),
                "query": row.get("query", ""), "image_url": row.get("image_url", ""),
                "person_box": person, "torso_box": torso,
                "clip_top": CLASSES[top], "clip_p_label": round(p_label, 4),
                "clip_p_top": round(probs[top], 4),
            })
    print(stats)


if __name__ == "__main__":
    main()
