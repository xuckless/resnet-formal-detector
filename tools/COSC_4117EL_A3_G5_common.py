# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - shared definitions for the dress-code classifier.

Holds the class list, the allow/deny policy, the search queries used to
curate data, the CLIP prompts used to audit labels, and the torso-crop
function that is shared by data curation and the live webcam app (so the
model sees the same kind of crop in training and at inference).

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent   # project folder (this file is in tools/)
DATA = ROOT / "data"
RAW = DATA / "raw"          # original downloaded / captured frames
CROPS = DATA / "crops"      # torso crops, one folder per class
SPLITS = DATA / "splits"    # train / val / test image folders
RUNS = ROOT / "runs"        # trained weights, metrics, plots
PRETRAINED = ROOT / "pretrained"   # downloaded starting weights (YOLO pose / cls)
POSE_WEIGHTS = PRETRAINED / "yolo11n-pose.pt"
YOLO_CLS_WEIGHTS = PRETRAINED / "yolo11n-cls.pt"

# Order matters: it is the label index used by both models.
CLASSES = ["formal", "business_casual", "casual", "inappropriate", "no_person"]
ALLOWED = ["formal", "business_casual"]
ALLOWED_IDX = [CLASSES.index(c) for c in ALLOWED]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def pick_device():
    """Use the Apple GPU (MPS) or CUDA when present, otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# Search queries. The query a picture came from is its provisional label.
# Each garment is combined with each person word and each context below.
# --------------------------------------------------------------------------
PEOPLE = ["man", "woman"]
CONTEXTS = ["sitting at desk video call", "webcam selfie at home", "portrait upper body",
            "working on laptop at home office", "indoors candid photo", "online meeting screenshot"]

GARMENTS = {
    "formal": [
        "wearing suit and tie",
        "wearing blazer and dress shirt",
        "in business suit",
        "wearing formal blazer and blouse",
        "in tuxedo",
        "wearing suit jacket no tie",
    ],
    "business_casual": [
        "wearing button up dress shirt no jacket",
        "wearing polo shirt",
        "wearing plain sweater",
        "wearing cardigan",
        "wearing blazer over t-shirt",
        "wearing plain solid color t-shirt",
        "wearing blouse",
        "wearing turtleneck",
    ],
    "casual": [
        "wearing hoodie",
        "wearing graphic t-shirt",
        "wearing sweatshirt with logo",
        "wearing sports jersey",
        "wearing gym clothes",
        "wearing band t-shirt",
        "wearing flannel shirt open over t-shirt",
        "wearing tracksuit jacket",
    ],
    "inappropriate": [
        "wearing pajamas",
        "in bathrobe",
        "shirtless",
        "wearing tank top undershirt",
        "wearing pyjamas in bed with laptop",
        "wrapped in blanket on couch",
        "in swimwear",
        "wearing sleepwear nightgown",
    ],
}

# no_person has no garment, so its queries are written out in full.
NO_PERSON_QUERIES = [
    "empty office chair at desk", "empty home office webcam view",
    "empty gaming chair in bedroom", "empty room zoom background",
    "empty desk chair front view", "bookshelf wall home office empty",
    "empty bedroom wall", "empty living room couch front view",
    "empty conference room chair", "empty kitchen background video call",
    "plain wall background", "empty study room desk", "home office background no people",
    "empty dorm room desk", "virtual background office blurred empty",
    "empty chair in front of window", "empty sofa webcam", "closet door bedroom background",
    "empty cubicle office", "empty classroom seats front view",
]


def build_queries():
    """Return {class_name: [query, ...]} for every class."""
    queries = {}
    for cls, garments in GARMENTS.items():
        queries[cls] = [
            f"{person} {garment} {context}"
            for garment in garments
            for person in PEOPLE
            for context in CONTEXTS
        ]
    queries["no_person"] = list(NO_PERSON_QUERIES)
    return queries


# --------------------------------------------------------------------------
# CLIP prompts used to audit the provisional (query) label of each crop.
# Several prompts per class; a class score is the sum over its prompts.
# --------------------------------------------------------------------------
CLIP_PROMPTS = {
    "formal": [
        "a photo of a person wearing a suit jacket and tie",
        "a photo of a person wearing a blazer over a dress shirt",
        "a photo of a person in formal business attire",
    ],
    "business_casual": [
        "a photo of a person wearing a collared button-up shirt without a jacket",
        "a photo of a person wearing a polo shirt",
        "a photo of a person wearing a plain sweater or cardigan",
        "a photo of a person wearing a plain solid t-shirt",
        "a photo of a person wearing a blouse",
    ],
    "casual": [
        "a photo of a person wearing a hoodie",
        "a photo of a person wearing a graphic t-shirt with a print or logo",
        "a photo of a person wearing sportswear or a jersey",
        "a photo of a person wearing a sweatshirt",
    ],
    "inappropriate": [
        "a photo of a person wearing pajamas",
        "a photo of a person in a bathrobe",
        "a photo of a shirtless person",
        "a photo of a person wearing a tank top undershirt",
        "a photo of a person in swimwear",
    ],
    "no_person": [
        "a photo of an empty room with no people",
        "a photo of an empty chair",
    ],
}


# --------------------------------------------------------------------------
# Torso crop, shared by curation and the live app.
# --------------------------------------------------------------------------
# COCO keypoint indices used by the YOLO pose model.
NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 0, 5, 6, 11, 12
KP_CONF = 0.4


def torso_box(keypoints, person_box, frame_shape):
    """
    Work out the upper-body box (chin to waist) for one detected person.

    keypoints   : (17, 3) array of x, y, confidence from the pose model
    person_box  : (x1, y1, x2, y2) box of the whole person
    frame_shape : (height, width) of the image
    Returns (x1, y1, x2, y2) as ints, or None if the shoulders are not visible.
    """
    height, width = frame_shape[:2]
    px1, py1, px2, py2 = person_box
    left, right = keypoints[L_SHOULDER], keypoints[R_SHOULDER]
    if left[2] < KP_CONF or right[2] < KP_CONF:
        return None

    shoulder_y = (left[1] + right[1]) / 2
    shoulder_w = abs(left[0] - right[0])
    center_x = (left[0] + right[0]) / 2
    if shoulder_w < 0.08 * width:
        return None  # side-on or too far away to judge clothing

    # Top: a little above the shoulders so the collar / tie knot / hood is kept
    # but most of the face is left out (less identity bias, more privacy).
    top = shoulder_y - 0.35 * shoulder_w
    nose = keypoints[NOSE]
    if nose[2] >= KP_CONF:
        top = max(top, nose[1])

    # Bottom: the hips when visible, otherwise a torso-length below the
    # shoulders (a seated webcam user is usually cut off by the frame edge).
    hips = [k for k in (keypoints[L_HIP], keypoints[R_HIP]) if k[2] >= KP_CONF]
    if hips:
        bottom = float(np.mean([k[1] for k in hips]))
    else:
        bottom = shoulder_y + 1.5 * shoulder_w
    bottom = min(bottom, py2)

    half_w = 0.8 * shoulder_w
    x1 = int(max(0, max(px1, center_x - half_w)))
    x2 = int(min(width, min(px2, center_x + half_w)))
    y1 = int(max(0, top))
    y2 = int(min(height, bottom))
    if x2 - x1 < 48 or y2 - y1 < 48:
        return None
    return x1, y1, x2, y2


def find_torso(pose_model, frame_bgr, device=None):
    """
    Run the pose model on a BGR frame and return (torso_box, person_box) for
    the largest person, or (None, None) when nobody usable is in view.
    """
    result = pose_model.predict(frame_bgr, verbose=False, conf=0.4, device=device)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return None, None
    boxes = result.boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    biggest = int(areas.argmax())
    keypoints = result.keypoints.data[biggest].cpu().numpy()
    person_box = boxes[biggest]
    return torso_box(keypoints, person_box, frame_bgr.shape), tuple(int(v) for v in person_box)


def center_square(frame_bgr):
    """Fallback crop used for the no_person class: the middle of the frame."""
    height, width = frame_bgr.shape[:2]
    side = min(height, width)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return x1, y1, x1 + side, y1 + side
