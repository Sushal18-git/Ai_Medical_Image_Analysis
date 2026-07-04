"""
model.py
--------
Deep learning segmentation model (U-Net) plus the inference pipeline used
by the Flask app.

IMPORTANT / HONEST NOTE ABOUT WEIGHTS
======================================
This file defines a real U-Net architecture in PyTorch and a real inference
path. However, no trained medical-imaging weights ship with this project
(organ/tumor segmentation weights are large, license-restricted, and need to
be trained on datasets like the Medical Segmentation Decathlon or LiTS).

To keep the app fully functional out of the box, `get_model()` will:
  1. Load weights/unet.pth if you drop trained weights there, OR
  2. Fall back to a classical computer-vision segmentation
     (Otsu thresholding + morphology) that runs INSTEAD of the untrained
     network, so the demo produces a meaningful mask rather than noise.

Once you train real weights (see README.md) and place them at
weights/unet.pth, the app automatically switches to true deep-learning
inference — no code changes required.
"""

import os
import cv2
import torch
import torch.nn as nn
import numpy as np

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights", "unet.pth")
IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# U-Net architecture
# ---------------------------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Standard 4-level U-Net for binary (organ/tumor) segmentation."""

    def __init__(self, in_channels=1, out_channels=1, base=32):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)

        self.out_conv = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return torch.sigmoid(self.out_conv(d1))


# ---------------------------------------------------------------------------
# Model loading (singleton)
# ---------------------------------------------------------------------------
_model_cache = {"model": None, "trained": False}


def get_model():
    """Returns (model, is_trained). Loads weights once and caches."""
    if _model_cache["model"] is not None:
        return _model_cache["model"], _model_cache["trained"]

    model = UNet(in_channels=1, out_channels=1).to(DEVICE)
    trained = False
    if os.path.exists(WEIGHTS_PATH):
        try:
            state = torch.load(WEIGHTS_PATH, map_location=DEVICE)
            model.load_state_dict(state)
            trained = True
        except Exception as e:
            print(f"[model] Could not load weights, using random init: {e}")
    model.eval()
    _model_cache["model"] = model
    _model_cache["trained"] = trained
    return model, trained


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess(image_bgr_or_gray):
    """Resize + normalize a raw image (any channel count) to a model-ready tensor."""
    if len(image_bgr_or_gray.shape) == 3:
        gray = cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr_or_gray

    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    # CLAHE improves contrast on CT/MRI-style grayscale images
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    norm = enhanced.astype(np.float32) / 255.0
    tensor = torch.from_numpy(norm)[None, None, :, :].to(DEVICE)
    return tensor, resized


# ---------------------------------------------------------------------------
# Classical CV fallback (used when no trained weights are present)
# ---------------------------------------------------------------------------
def classical_segmentation(gray_resized):
    """Otsu threshold + morphological cleanup as an interpretable fallback."""
    blurred = cv2.GaussianBlur(gray_resized, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Keep the largest connected components (organs are usually large blobs;
    # this suppresses small noisy speckles typical of raw Otsu output).
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        # stats[0] is background; find the largest non-background component(s)
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = 1 + np.argmax(areas)
        clean_mask = np.uint8(labels == largest) * 255
    else:
        clean_mask = mask
    return clean_mask


# ---------------------------------------------------------------------------
# Public inference entry point
# ---------------------------------------------------------------------------
def segment(image_bgr):
    """
    Runs segmentation on a raw image (as loaded by cv2.imread, BGR or gray).
    Returns: dict with keys
        mask        -> uint8 binary mask (0/255), shape (IMG_SIZE, IMG_SIZE)
        resized_img -> the grayscale image the mask corresponds to
        method      -> "deep-learning" or "classical-cv (no trained weights found)"
    """
    tensor, resized_gray = preprocess(image_bgr)
    model, trained = get_model()

    if trained:
        with torch.no_grad():
            pred = model(tensor)[0, 0].cpu().numpy()
        mask = np.uint8(pred > 0.5) * 255
        method = "deep-learning (U-Net)"
    else:
        mask = classical_segmentation(resized_gray)
        method = "classical-cv (no trained U-Net weights found — see README.md)"

    return {"mask": mask, "resized_img": resized_gray, "method": method}


def dice_score(mask_a, mask_b):
    """Dice similarity coefficient between two binary masks (0/255 or 0/1)."""
    a = (mask_a > 0).astype(np.uint8)
    b = (mask_b > 0).astype(np.uint8)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    intersection = np.sum(a * b)
    total = np.sum(a) + np.sum(b)
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)
