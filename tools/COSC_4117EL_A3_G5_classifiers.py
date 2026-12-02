# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - one interface over the two trained classifiers.

ResNetClassifier and YoloClassifier both take a BGR torso crop and return
a probability for every class in common.CLASSES order, so the evaluation
script and the webcam app can treat them the same way. Also holds the
allow / deny decision rule.

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import json

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from COSC_4117EL_A3_G5_common import ALLOWED_IDX, CLASSES, RUNS, pick_device
from COSC_4117EL_A3_G5_train_resnet import build_model, eval_transforms

POLICY_FILE = RUNS / "policy.json"
DEFAULT_THRESHOLD = 0.80


class ResNetClassifier:
    name = "ResNet"

    def __init__(self, weights=RUNS / "resnet" / "best.pth", device=None):
        self.device = device or pick_device()
        checkpoint = torch.load(weights, map_location=self.device)
        self.name = checkpoint["arch"].replace("resnet", "ResNet-")
        self.model = build_model(checkpoint["arch"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, crop_bgr):
        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        batch = eval_transforms(pil).unsqueeze(0).to(self.device)
        return self.model(batch).softmax(1)[0].cpu().numpy()


class YoloClassifier:
    name = "YOLO11n-cls"

    def __init__(self, weights=RUNS / "yolo" / "best.pt", device=None):
        self.device = device or pick_device()
        self.model = YOLO(str(weights))
        # YOLO orders classes alphabetically; map them onto our order.
        names = self.model.names
        self.order = [next(i for i, n in names.items() if n == c) for c in CLASSES]

    def predict(self, crop_bgr):
        # Squash to 224x224 ourselves so both models see the same pixels.
        squashed = cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_AREA)
        result = self.model.predict(squashed, imgsz=224, verbose=False, device=self.device)[0]
        return result.probs.data.cpu().numpy()[self.order]


def load_threshold(model_key):
    """Allow threshold chosen by COSC_4117EL_A3_G5_evaluate.py for this model, or the default."""
    if POLICY_FILE.exists():
        with open(POLICY_FILE) as handle:
            return json.load(handle).get(model_key, {}).get("threshold", DEFAULT_THRESHOLD)
    return DEFAULT_THRESHOLD


def allowed_probability(probs):
    """Total probability given to the allowed classes (works on one row or many)."""
    return np.asarray(probs)[..., ALLOWED_IDX].sum(-1)


def decide(probs, threshold):
    """Default-deny: pass only when the allowed classes are confident enough."""
    return allowed_probability(probs) >= threshold
