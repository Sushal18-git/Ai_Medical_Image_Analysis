# SEGMENT/DX — AI Medical Image Analysis

A Flask + PyTorch web app for CT/MRI organ/tumor segmentation: upload a
scan, view original vs. segmented side by side, evaluate against a
ground-truth mask with the Dice score, download results, and browse
patient history.

## Features

- Upload CT/MRI image (PNG/JPG/BMP/TIFF)
- Segmentation via a PyTorch U-Net (falls back to classical CV if no
  trained weights are present — see note below)
- Side-by-side original vs. segmented viewer with boundary overlay
- Dice score evaluation against an optional ground-truth mask
- Download original / mask / overlay images
- Patient history log backed by SQLite

## Quick start

```bash
cd medical_seg_app
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000

## About the model — read this

model.py defines a real 4-level U-Net in PyTorch and a real inference
path. No pretrained organ/tumor weights ship with this repo — medical
segmentation weights are large, dataset-licensed, and need real training.

So the app is honest about what it's running:

- If you place trained weights at weights/unet.pth, the app loads them
  and runs true deep-learning inference. The UI's method tag will read
  "deep-learning (U-Net)".
- If no weights are found, it automatically falls back to a classical
  computer-vision pipeline (Otsu thresholding + morphological cleanup +
  largest-connected-component selection) so the demo still produces a
  sensible mask instead of noise from an untrained network. The UI's
  method tag will read "classical-cv (no trained U-Net weights found)".

### Training your own weights

1. Get a labeled dataset, e.g. the Medical Segmentation Decathlon
   (medicaldecathlon.com) or LiTS (Liver Tumor Segmentation).
2. Convert volumes to 2D slices (image, mask) pairs, resized to 256x256.
3. Train UNet from model.py with a Dice + BCE loss, e.g.:

```python
from model import UNet
import torch, torch.nn as nn

model = UNet(in_channels=1, out_channels=1)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
bce = nn.BCELoss()

def dice_loss(pred, target, eps=1e-6):
    inter = (pred * target).sum()
    return 1 - (2 * inter + eps) / (pred.sum() + target.sum() + eps)

for images, masks in dataloader:
    preds = model(images)
    loss = bce(preds, masks) + dice_loss(preds, masks)
    optimizer.zero_grad(); loss.backward(); optimizer.step()

torch.save(model.state_dict(), "weights/unet.pth")
```

4. Restart the app — it will pick up the new weights automatically.

## Project structure

medical_seg_app/
- app.py               Flask routes (upload, segment, download, history)
- model.py              U-Net architecture + inference + Dice score
- utils.py               Overlay rendering + SQLite patient history
- requirements.txt
- templates/index.html    Upload / viewer console
- templates/history.html  Patient history log
- static/css/style.css    Design system
- static/js/main.js       Upload + rendering logic
- uploads/               (runtime scratch space)
- results/                Saved original/mask/overlay PNGs
- weights/unet.pth       Drop trained weights here (optional)
- patient_history.db     SQLite DB (auto-created)

## API

- POST /api/segment — multipart form: ct_image (required), gt_mask
  (optional), patient_name, patient_id. Returns JSON with image URLs,
  method used, Dice score, and record ID.
- GET /api/history — JSON array of all past records.
- GET /download/<original|mask|overlay>/<record_id> — file download
  (add ?inline=1 to render instead of downloading).

## Notes on clinical use

This is a demonstration / educational scaffold, not a medical device.
It is not validated, not FDA/CE cleared, and must not be used for real
diagnostic or treatment decisions.
