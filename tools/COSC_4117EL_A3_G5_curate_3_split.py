# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - data curation step 3: split and contact sheets.

Reads data/crops_manifest.csv, takes the crops that passed the CLIP audit
and writes a stratified train / val / test split as image folders
(data/splits/<split>/<class>/), the layout both torchvision's ImageFolder
and Ultralytics YOLO classification expect.

All crops from one search query go to the same split, so near-identical
pictures returned by one query cannot leak from train into test.

The un-cropped originals of the test split are copied to data/frames_test/
for the full-pipeline headless test (COSC_4117EL_A3_G5_evaluate.py --frames data/frames_test).

Also writes contact sheets (grids of thumbnails) to data/review/ so a human
can eyeball every class and delete wrong labels before training.

Usage: python COSC_4117EL_A3_G5_curate_3_split.py [--seed 0]

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import argparse
import csv
import random
import shutil
from collections import defaultdict

from PIL import Image, ImageDraw

from COSC_4117EL_A3_G5_common import CLASSES, DATA, RAW, SPLITS

MANIFEST = DATA / "crops_manifest.csv"
REVIEW = DATA / "review"
FRAMES_TEST = DATA / "frames_test"   # un-cropped originals of the test split
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
THUMB, COLUMNS, ROWS = 128, 12, 8


def contact_sheets(name, paths):
    """Save grids of thumbnails, with each file's short name under it."""
    per_sheet = COLUMNS * ROWS
    for sheet_index in range(0, len(paths), per_sheet):
        sheet = Image.new("RGB", (COLUMNS * THUMB, ROWS * (THUMB + 12)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, path in enumerate(paths[sheet_index:sheet_index + per_sheet]):
            thumb = Image.open(path).convert("RGB").resize((THUMB, THUMB))
            x, y = (i % COLUMNS) * THUMB, (i // COLUMNS) * (THUMB + 12)
            sheet.paste(thumb, (x, y))
            draw.text((x + 2, y + THUMB), path.stem[:10], fill="black")
        REVIEW.mkdir(parents=True, exist_ok=True)
        sheet.save(REVIEW / f"{name}_{sheet_index // per_sheet:02d}.jpg", quality=85)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    with open(MANIFEST) as handle:
        rows = [r for r in csv.DictReader(handle) if (DATA / r["crop"]).exists()]

    kept = [r for r in rows if r["keep"] == "1"]
    flagged = [r for r in rows if r["keep"] != "1"]

    if SPLITS.exists():
        shutil.rmtree(SPLITS)
    if REVIEW.exists():
        shutil.rmtree(REVIEW)
    if FRAMES_TEST.exists():
        shutil.rmtree(FRAMES_TEST)

    counts = defaultdict(lambda: defaultdict(int))
    for cls in CLASSES:
        # Group by query, then deal whole groups out to the splits.
        groups = defaultdict(list)
        for row in kept:
            if row["label"] == cls:
                groups[row["query"]].append(row)
        ordered = list(groups.values())
        rng.shuffle(ordered)
        total = sum(len(g) for g in ordered)

        assigned = {"train": [], "val": [], "test": []}
        for group in ordered:
            # Put the group in whichever split is furthest below its target.
            split = min(assigned, key=lambda s: len(assigned[s]) / (FRACTIONS[s] * total + 1e-9))
            assigned[split].extend(group)

        for split, members in assigned.items():
            folder = SPLITS / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for row in members:
                source = DATA / row["crop"]
                shutil.copy(source, folder / source.name)
                if split == "test":
                    # Keep the original picture too, so COSC_4117EL_A3_G5_evaluate.py --frames can
                    # test the whole pipeline (pose -> crop -> classify) headless.
                    raw_folder = FRAMES_TEST / cls
                    raw_folder.mkdir(parents=True, exist_ok=True)
                    shutil.copy(RAW / row["raw_file"], raw_folder / source.name)
            counts[cls][split] = len(members)

        contact_sheets(f"kept_{cls}", sorted(DATA / r["crop"] for r in kept if r["label"] == cls))
        contact_sheets(f"flagged_{cls}", sorted(DATA / r["crop"] for r in flagged if r["label"] == cls))

    print(f"{'class':18s} train   val  test  flagged")
    for cls in CLASSES:
        n_flagged = sum(1 for r in flagged if r["label"] == cls)
        c = counts[cls]
        print(f"{cls:18s} {c['train']:5d} {c['val']:5d} {c['test']:5d}  {n_flagged:7d}")


if __name__ == "__main__":
    main()
