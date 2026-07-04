"""
utils.py
--------
Small helpers: overlay rendering and the SQLite-backed patient history store.
"""

import os
import sqlite3
import time
import cv2
import numpy as np

DB_PATH = os.path.join(os.path.dirname(__file__), "patient_history.db")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def make_overlay(gray_img, mask, color=(56, 189, 172), alpha=0.45):
    """Overlay a binary mask on a grayscale image in a chosen BGR color."""
    base = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    color_layer = np.zeros_like(base)
    color_layer[mask > 0] = color
    overlay = cv2.addWeighted(color_layer, alpha, base, 1 - alpha, 0)
    # draw a crisp contour on top so the boundary is legible
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color, 1)
    return overlay


# ---------------------------------------------------------------------------
# Patient history (SQLite)
# ---------------------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            patient_id TEXT,
            created_at TEXT,
            original_path TEXT,
            mask_path TEXT,
            overlay_path TEXT,
            method TEXT,
            dice REAL
        )
        """
    )
    conn.commit()
    conn.close()


def add_record(patient_name, patient_id, original_path, mask_path, overlay_path, method, dice):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO records
           (patient_name, patient_id, created_at, original_path, mask_path,
            overlay_path, method, dice)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            patient_name,
            patient_id,
            time.strftime("%Y-%m-%d %H:%M:%S"),
            original_path,
            mask_path,
            overlay_path,
            method,
            dice,
        ),
    )
    conn.commit()
    record_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return record_id


def get_history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM records ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_record(record_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    conn.close()
    return dict(row) if row else None
