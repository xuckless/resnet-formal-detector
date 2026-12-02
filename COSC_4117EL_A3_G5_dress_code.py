# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3, Group 5: real-time dress-code check with a CNN
using Transfer Learning (from ResNet-50).

Based on the course sample CNN_ResNet_Sample.py. The webcam shows a person
sitting at their desk and the program says whether what they are wearing is
acceptable for a business setting.

Classes:
    formal           suit jacket / blazer with a dress shirt        -> allowed
    business_casual  dress shirt, blouse, polo, plain sweater,
                     cardigan, blazer over a t-shirt, plain t-shirt  -> allowed
    casual           hoodie, graphic t-shirt, sportswear             -> not allowed
    inappropriate    pajamas, bathrobe, shirtless, undershirt        -> not allowed
    no_person        nobody in front of the camera                   -> not allowed

Flow of the program:

1. Load the data:
- unlike the sample, the pictures are not captured with the 'c' key. A few
  webcam captures of one person would not cover enough outfits, so the
  dataset was built beforehand (about 6,300 torso crops, see the report) and
  is read from data/splits/train and data/splits/val, one folder per class.

2. Train our CNN using Transfer Learning (from ResNet - residual networks):
- we initialize ResNet-50 with weights pre-trained on ImageNet and replace
  the final fully connected layer with a new one for our five classes.
- stage 1: all layers are frozen except the new final layer (as in the sample).
- stage 2: the residual blocks are unfrozen and fine-tuned with small
  learning rates, so the features adapt from ImageNet objects to clothing.
- the trained weights are saved; if they already exist, training is skipped.

3. Test the model with webcam input:
- a small pose model finds the person's shoulders and the torso is cropped
  out of the frame, so the CNN looks at the clothes and not the background.
- the crop is classified, the result is smoothed over a few frames and the
  verdict (ALLOWED / NOT ALLOWED), class and confidence are drawn on screen.
- press 'm' or click the button to switch between ResNet and YOLO (bonus)
- press 'q' key to quit

Generative AI note: this code was written with the help of Claude
(Anthropic), starting from the course sample.
"""

# Import necessary libraries
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# ImageFolder orders classes alphabetically, so the list is kept in that order.
CLASSES = ['business_casual', 'casual', 'formal', 'inappropriate', 'no_person']
ALLOWED = ['formal', 'business_casual']

TRAIN_DIR = 'data/splits/train'
VAL_DIR = 'data/splits/val'
RESNET_PATH = 'models/resnet50_dress_code.pth'      # our trained ResNet-50
YOLO_PATH = 'models/yolo11n_cls_dress_code.pt'      # YOLO trained on the same data (bonus)
POSE_PATH = 'models/yolo11n-pose.pt'                # pre-trained pose model, used for cropping only

EPOCHS_HEAD = 4     # stage 1: only the final layer learns
EPOCHS_FINE = 16    # stage 2: the whole network is fine-tuned
BATCH_SIZE = 32

# The outfit passes only if P(formal) + P(business_casual) reaches this value.
# The values were picked on the validation set so that at most 5% of
# casual / inappropriate / empty frames are let through.
ALLOW_THRESHOLD = {'resnet': 0.54, 'yolo': 0.89}

# Setup device for PyTorch (CUDA, the Apple GPU, or the CPU).
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

# Transformations for training images. The random changes imitate what
# differs between webcams and rooms: framing, lighting, colour, blur and
# objects in front of the body (desk, microphone, hands).
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
    transforms.ToTensor(),
    # Normalize according to values suitable for ResNet.
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])

# Transformations for validation and for webcam frames: no randomness.
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize to fit ResNet's input size.
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# 2. Train the CNN using transfer learning
# ---------------------------------------------------------------------------
def build_model(pretrained):
    """ResNet-50 with its final layer replaced by one for our five classes."""
    model = resnet50(weights='IMAGENET1K_V1' if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model.to(device)


def run_epoch(model, dataloader, criterion, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()  # Zero out any gradient from the previous step.
                loss.backward()        # Compute the gradients.
                optimizer.step()       # Update the weights.
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


def train_model(save_path=RESNET_PATH, epochs_head=EPOCHS_HEAD, epochs_fine=EPOCHS_FINE):
    """Fine-tune the pre-trained ResNet-50 on our dataset and save the best weights."""
    # 1. Load the data: one folder per class, as in the sample's data/classN folders.
    train_data = ImageFolder(TRAIN_DIR, transform=train_transforms)
    val_data = ImageFolder(VAL_DIR, transform=test_transforms)
    assert train_data.classes == CLASSES, 'class folders do not match CLASSES'
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=64, num_workers=2)
    print(f'{len(train_data)} training and {len(val_data)} validation images on {device}')

    # Load the pre-trained ResNet-50 model with a new final layer.
    model = build_model(pretrained=True)

    # The classes are not the same size, so rarer classes get a larger weight.
    counts = torch.bincount(torch.tensor(train_data.targets)).float()
    weights = (counts.sum() / (len(CLASSES) * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    best_accuracy = 0.0
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    def fit(num_epochs, optimizer, stage):
        nonlocal best_accuracy
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        for epoch in range(num_epochs):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, criterion)
            scheduler.step()
            print(f'[{stage}] Epoch {epoch+1}/{num_epochs}, Loss: {train_loss:.4f}, '
                  f'Train acc: {train_acc:.3f}, Val acc: {val_acc:.3f}')
            # Keep the weights that do best on images the model was not trained on.
            if val_acc > best_accuracy:
                best_accuracy = val_acc
                torch.save(model.state_dict(), save_path)

    # Stage 1: freeze all layers in the model. We only train the final layer.
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True
    fit(epochs_head, optim.Adam(model.fc.parameters(), lr=0.001), 'final layer')

    # Stage 2: unfreeze the residual blocks. Early blocks hold general features
    # (edges, textures), so they get smaller learning rates than later ones.
    learning_rates = {'layer1': 1e-5, 'layer2': 2e-5, 'layer3': 5e-5, 'layer4': 1e-4}
    groups = [{'params': model.fc.parameters(), 'lr': 5e-4}]
    for name, lr in learning_rates.items():
        block = getattr(model, name)
        for param in block.parameters():
            param.requires_grad = True
        groups.append({'params': block.parameters(), 'lr': lr})
    fit(epochs_fine, optim.AdamW(groups, weight_decay=0.01), 'fine-tune')

    print(f'Model saved to {save_path} (best validation accuracy {best_accuracy:.3f})')


# ---------------------------------------------------------------------------
# 3. Test the model with webcam input
# ---------------------------------------------------------------------------
def find_torso(pose_model, frame):
    """
    Find the largest person in the frame and return the box of their upper
    body (chin to waist) as (x1, y1, x2, y2), or None if nobody is visible.
    """
    result = pose_model.predict(frame, verbose=False, conf=0.4, device=device)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    biggest = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax()
    points = result.keypoints.data[biggest].cpu().numpy()  # 17 body points: x, y, confidence
    px1, py1, px2, py2 = boxes[biggest]
    nose, left, right = points[0], points[5], points[6]    # nose and the two shoulders
    hips = [p for p in (points[11], points[12]) if p[2] >= 0.4]

    height, width = frame.shape[:2]
    if left[2] < 0.4 or right[2] < 0.4:
        return None  # shoulders not visible
    shoulder_y = (left[1] + right[1]) / 2
    shoulder_w = abs(left[0] - right[0])
    center_x = (left[0] + right[0]) / 2
    if shoulder_w < 0.08 * width:
        return None  # side-on or too far away to judge the clothes

    # Top: just above the shoulders, so the collar or tie is kept but most of
    # the face is left out. Bottom: the hips, or a torso-length below the
    # shoulders when the desk or the frame edge hides them.
    top = shoulder_y - 0.35 * shoulder_w
    if nose[2] >= 0.4:
        top = max(top, nose[1])
    bottom = np.mean([p[1] for p in hips]) if hips else shoulder_y + 1.5 * shoulder_w
    x1 = int(max(0, px1, center_x - 0.8 * shoulder_w))
    x2 = int(min(width, px2, center_x + 0.8 * shoulder_w))
    y1 = int(max(0, top))
    y2 = int(min(height, py2, bottom))
    if x2 - x1 < 48 or y2 - y1 < 48:
        return None
    return x1, y1, x2, y2


def predict_resnet(model, crop):
    """Return the probability of each class for one BGR image crop."""
    image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    # Add an extra dimension at position 0 to create a batch of one image.
    input_img = test_transforms(image).unsqueeze(0).to(device)
    with torch.no_grad():  # It doesn't need to keep track of gradients.
        output = model(input_img)
    return torch.softmax(output, 1)[0].cpu().numpy()


def predict_yolo(model, crop):
    """Same as predict_resnet, for the YOLO classification model."""
    crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    result = model.predict(crop, imgsz=224, verbose=False, device=device)[0]
    probs = result.probs.data.cpu().numpy()
    # Put YOLO's class order into ours (both are alphabetical, but be safe).
    return np.array([probs[list(model.names.values()).index(c)] for c in CLASSES])


def draw_results(frame, torso, probs, passed, model_name, threshold, fps):
    """Draw the torso box, verdict, per-class confidence bars, button and FPS."""
    height, width = frame.shape[:2]
    green, red, white, dark = (80, 200, 80), (60, 60, 230), (255, 255, 255), (30, 30, 30)
    font = cv2.FONT_HERSHEY_SIMPLEX
    colour = green if passed else red
    best = int(np.argmax(probs))

    if torso is not None:
        cv2.rectangle(frame, torso[:2], torso[2:], colour, 3)

    # Verdict banner along the bottom.
    cv2.rectangle(frame, (0, height - 60), (width, height), colour, -1)
    verdict = 'ALLOWED' if passed else 'NOT ALLOWED'
    text = f"{verdict}  |  {CLASSES[best].replace('_', ' ')}  {probs[best] * 100:.0f}%"
    cv2.putText(frame, text, (15, height - 20), font, 0.9, white, 2, cv2.LINE_AA)

    # One confidence bar per class, top right.
    x = width - 290
    cv2.rectangle(frame, (x - 10, 5), (width - 5, 63 + 26 * len(CLASSES)), dark, -1)
    for i, name in enumerate(CLASSES):
        y = 30 + 26 * i
        bar_colour = green if name in ALLOWED else red
        cv2.putText(frame, name.replace('_', ' '), (x, y), font, 0.45, white, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (x + 125, y - 12), (x + 255, y + 2), (90, 90, 90), 1)
        cv2.rectangle(frame, (x + 125, y - 12), (x + 125 + int(130 * probs[i]), y + 2), bar_colour, -1)
    allowed_prob = sum(probs[CLASSES.index(c)] for c in ALLOWED)
    cv2.putText(frame, f'P(allowed) {allowed_prob:.2f}  need {threshold:.2f}',
                (x, 38 + 26 * len(CLASSES)), font, 0.45, white, 1, cv2.LINE_AA)

    # Switch-model button and FPS counter, top left.
    bx1, by1, bx2, by2 = BUTTON
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), dark, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), white, 1)
    cv2.putText(frame, f'[M] {model_name}', (bx1 + 10, by2 - 13), font, 0.6, white, 2, cv2.LINE_AA)
    cv2.putText(frame, f'{fps:.0f} FPS', (bx1, by2 + 25), font, 0.6, white, 2, cv2.LINE_AA)


BUTTON = (10, 10, 250, 50)  # x1, y1, x2, y2 of the on-screen switch-model button
DISPLAY_WIDTH = 1280        # webcam frames wider than this are scaled down


def run_webcam():
    """Use the trained model for live predictions using the webcam feed."""
    # Load the trained ResNet-50 weights and set the model to evaluation mode.
    resnet = build_model(pretrained=False)
    resnet.load_state_dict(torch.load(RESNET_PATH, map_location=device))
    resnet.eval()
    models = {'resnet': ('ResNet-50', lambda crop: predict_resnet(resnet, crop))}
    # The YOLO classifier is optional (bonus comparison).
    if os.path.exists(YOLO_PATH):
        yolo = YOLO(YOLO_PATH)
        models['yolo'] = ('YOLO11n-cls', lambda crop: predict_yolo(yolo, crop))
    pose_model = YOLO(POSE_PATH)

    # 'active' is the model in use; 'probs' is the smoothed prediction.
    state = {'active': 'resnet', 'probs': None}

    def switch_model():
        names = list(models)
        state['active'] = names[(names.index(state['active']) + 1) % len(names)]
        state['probs'] = None  # do not mix the two models' predictions

    def on_mouse(event, x, y, flags, param):
        inside = BUTTON[0] <= x <= BUTTON[2] and BUTTON[1] <= y <= BUTTON[3]
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            switch_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        # On macOS the first run only triggers the permission prompt and fails.
        raise SystemExit('Could not open the webcam. Allow camera access for your terminal '
                         '(macOS: System Settings > Privacy & Security > Camera), then run again.')
    # A resizable window, sized and placed explicitly once the first frame is
    # known. (Left to size itself, the window can open as a tiny stub on macOS.)
    cv2.namedWindow('Predictions', cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.setMouseCallback('Predictions', on_mouse)
    window_sized = False
    fps = 0.0

    while True:
        start = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # mirror image, as people expect from a webcam
        # Full-HD webcams give frames larger than many screens; scale them down.
        if frame.shape[1] > DISPLAY_WIDTH:
            scale = DISPLAY_WIDTH / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # Crop the torso. With nobody in view, the centre of the frame is used
        # and the model is expected to answer 'no_person'.
        torso = find_torso(pose_model, frame)
        if torso is not None:
            x1, y1, x2, y2 = torso
        else:
            height, width = frame.shape[:2]
            side = min(height, width)
            x1, y1 = (width - side) // 2, (height - side) // 2
            x2, y2 = x1 + side, y1 + side

        # Preprocess the crop and get predictions from the active model.
        model_name, predict = models[state['active']]
        probs = predict(frame[y1:y2, x1:x2])

        # Average with the previous frames so the label does not flicker.
        if state['probs'] is None:
            state['probs'] = probs
        else:
            state['probs'] = 0.25 * probs + 0.75 * state['probs']
        probs = state['probs']

        # Default-deny: allowed only when the allowed classes are confident enough.
        threshold = ALLOW_THRESHOLD[state['active']]
        passed = sum(probs[CLASSES.index(c)] for c in ALLOWED) >= threshold

        # Display the predictions on the frame.
        elapsed = time.perf_counter() - start
        fps = 1 / elapsed if fps == 0 else 0.9 * fps + 0.1 / elapsed
        draw_results(frame, torso, probs, passed, model_name, threshold, fps)
        cv2.imshow('Predictions', frame)
        if not window_sized:
            cv2.resizeWindow('Predictions', frame.shape[1], frame.shape[0])
            cv2.moveWindow('Predictions', 60, 60)
            window_sized = True

        # 'm' switches the model, 'q' exits the loop.
        key = cv2.waitKey(1) & 0xFF
        if key == ord('m'):
            switch_model()
        if key == ord('q'):
            break

    # Cleanup resources.
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # Train only when there are no saved weights yet (takes about 20 minutes
    # on an Apple M2 Pro; delete the file to train again).
    if not os.path.exists(RESNET_PATH):
        train_model()
    run_webcam()
