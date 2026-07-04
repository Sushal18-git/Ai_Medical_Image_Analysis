"""
app.py
------
Flask backend for the AI Medical Image Analysis app.

Routes
------
GET  /                -> upload UI
POST /api/segment      -> upload CT/MRI (+ optional ground-truth mask),
                          run segmentation, store record, return JSON
GET  /api/history       -> JSON list of past records
GET  /history           -> patient history UI
GET  /download/<kind>/<record_id>  -> download original/mask/overlay image
"""

import os
import uuid
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file, abort
from werkzeug.utils import secure_filename

from model import segment, dice_score
from utils import init_db, add_record, get_history, get_record, make_overlay

BASE_DIR = os.path.dirname(__file__)
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
RESULT_DIR = os.path.join(BASE_DIR, "results")
ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
init_db()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def read_upload_as_cv2(file_storage):
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    return img


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/history")
def history_page():
    return render_template("history.html")


@app.route("/api/history")
def api_history():
    return jsonify(get_history())


@app.route("/api/segment", methods=["POST"])
def api_segment():
    if "ct_image" not in request.files or request.files["ct_image"].filename == "":
        return jsonify({"error": "No CT/MRI image uploaded."}), 400

    ct_file = request.files["ct_image"]
    if not allowed_file(ct_file.filename):
        return jsonify({"error": "Unsupported file type."}), 400

    patient_name = request.form.get("patient_name", "Unknown").strip() or "Unknown"
    patient_id = request.form.get("patient_id", "").strip() or "N/A"

    img = read_upload_as_cv2(ct_file)
    if img is None:
        return jsonify({"error": "Could not decode image."}), 400

    result = segment(img)
    mask = result["mask"]
    resized_gray = result["resized_img"]
    method = result["method"]

    overlay = make_overlay(resized_gray, mask)

    # Optional ground-truth mask for Dice evaluation
    dice = None
    if "gt_mask" in request.files and request.files["gt_mask"].filename != "":
        gt_file = request.files["gt_mask"]
        if allowed_file(gt_file.filename):
            gt_img = read_upload_as_cv2(gt_file)
            if gt_img is not None:
                if len(gt_img.shape) == 3:
                    gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2GRAY)
                gt_resized = cv2.resize(
                    gt_img, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST
                )
                gt_bin = np.uint8(gt_resized > 127) * 255
                dice = round(dice_score(mask, gt_bin), 4)

    uid = uuid.uuid4().hex[:12]
    original_name = f"{uid}_original.png"
    mask_name = f"{uid}_mask.png"
    overlay_name = f"{uid}_overlay.png"

    cv2.imwrite(os.path.join(RESULT_DIR, original_name), resized_gray)
    cv2.imwrite(os.path.join(RESULT_DIR, mask_name), mask)
    cv2.imwrite(os.path.join(RESULT_DIR, overlay_name), overlay)

    record_id = add_record(
        patient_name=patient_name,
        patient_id=patient_id,
        original_path=original_name,
        mask_path=mask_name,
        overlay_path=overlay_name,
        method=method,
        dice=dice,
    )

    return jsonify(
        {
            "record_id": record_id,
            "patient_name": patient_name,
            "patient_id": patient_id,
            "method": method,
            "dice": dice,
            "original_url": f"/download/original/{record_id}?inline=1",
            "mask_url": f"/download/mask/{record_id}?inline=1",
            "overlay_url": f"/download/overlay/{record_id}?inline=1",
        }
    )


@app.route("/download/<kind>/<int:record_id>")
def download(kind, record_id):
    record = get_record(record_id)
    if not record:
        abort(404)

    field_map = {
        "original": "original_path",
        "mask": "mask_path",
        "overlay": "overlay_path",
    }
    if kind not in field_map:
        abort(404)

    path = os.path.join(RESULT_DIR, record[field_map[kind]])
    if not os.path.exists(path):
        abort(404)

    as_attachment = request.args.get("inline") != "1"
    download_name = f"{record['patient_id']}_{kind}.png"
    return send_file(path, as_attachment=as_attachment, download_name=download_name)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
