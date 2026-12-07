import os
import cv2
import numpy as np
from PIL import Image

os.makedirs("assets", exist_ok=True)

DPI = 300

def mm_to_px(mm):
    return int(round(mm / 25.4 * DPI))

def generate_220x220_sheet(
    work_w_mm=220.0,
    work_h_mm=220.0,
    tag_size_mm=25.0,
):
    """
    Generates an exact-scale A3 PDF (420 x 297 mm) containing ONLY the 220 x 220 mm
    workspace square with ID 0, 1, 2, 3 centered directly on its four corners.
    """
    # A3 Landscape (420 x 297 mm) fits a 220 x 220 mm square with plenty of margin
    a3_w_mm, a3_h_mm = 420.0, 297.0
    canvas = np.ones((mm_to_px(a3_h_mm), mm_to_px(a3_w_mm), 3), dtype=np.uint8) * 255

    # Add a 16 mm outer padding around the 220 x 220 mm square so the corner tags fit inside the cut line
    pad_mm = 16.0
    sheet_w_mm = work_w_mm + 2 * pad_mm   # 252 mm
    sheet_h_mm = work_h_mm + 2 * pad_mm   # 252 mm

    sx0_mm = (a3_w_mm - sheet_w_mm) / 2.0
    sy0_mm = (a3_h_mm - sheet_h_mm) / 2.0

    # Outer cut outline (252 x 252 mm)
    sx1, sy1 = mm_to_px(sx0_mm), mm_to_px(sy0_mm)
    sx2, sy2 = mm_to_px(sx0_mm + sheet_w_mm), mm_to_px(sy0_mm + sheet_h_mm)
    cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (0, 0, 0), 3)

    # Exact 220 x 220 mm workspace square
    wx0_mm = sx0_mm + pad_mm
    wy0_mm = sy0_mm + pad_mm
    wx1, wy1 = mm_to_px(wx0_mm), mm_to_px(wy0_mm)
    wx2, wy2 = mm_to_px(wx0_mm + work_w_mm), mm_to_px(wy0_mm + work_h_mm)
    cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), (180, 140, 60), 2)

    # Center crosshair at (110, 110 mm)
    cx_mid = mm_to_px(wx0_mm + work_w_mm / 2.0)
    cy_mid = mm_to_px(wy0_mm + work_h_mm / 2.0)
    cross = mm_to_px(8.0)
    cv2.line(canvas, (cx_mid - cross, cy_mid), (cx_mid + cross, cy_mid), (0, 0, 220), 2)
    cv2.line(canvas, (cx_mid, cy_mid - cross), (cx_mid, cy_mid + cross), (0, 0, 220), 2)
    cv2.putText(
        canvas,
        "CENTER (110, 110 mm)",
        (cx_mid + mm_to_px(4), cy_mid + mm_to_px(2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 220),
        2,
        cv2.LINE_AA,
    )

    # Place 25 x 25 mm ArUco tags centered directly on the 4 corners of the 220 x 220 mm square
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tag_px = (mm_to_px(tag_size_mm) // 6) * 6

    corners = [
        (0, wx0_mm,             wy0_mm,             "ID 0 (0, 0)"),
        (1, wx0_mm + work_w_mm, wy0_mm,             "ID 1 (220, 0)"),
        (2, wx0_mm + work_w_mm, wy0_mm + work_h_mm, "ID 2 (220, 220)"),
        (3, wx0_mm,             wy0_mm + work_h_mm, "ID 3 (0, 220)"),
    ]

    for marker_id, mx_mm, my_mm, label in corners:
        cx, cy = mm_to_px(mx_mm), mm_to_px(my_mm)
        x1, y1 = cx - tag_px // 2, cy - tag_px // 2
        x2, y2 = x1 + tag_px, y1 + tag_px

        # White quiet-zone background
        q = mm_to_px(3.5)
        cv2.rectangle(canvas, (x1 - q, y1 - q), (x2 + q, y2 + q), (255, 255, 255), -1)

        marker_gray = cv2.aruco.generateImageMarker(aruco_dict, marker_id, tag_px)
        marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)
        canvas[y1:y2, x1:x2] = marker_bgr

        ly = (y2 + mm_to_px(7)) if marker_id in (0, 1) else (y1 - mm_to_px(3))
        cv2.putText(
            canvas,
            label,
            (x1 - mm_to_px(1), ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    # 50 mm scale verification bar at the bottom
    rx1, ry1 = mm_to_px(wx0_mm + 25), mm_to_px(sy0_mm + sheet_h_mm - 7)
    rx2, ry2 = rx1 + mm_to_px(50.0), ry1 + mm_to_px(2.5)
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        "Scale Check: MUST measure 50 mm (5.0 cm) | Print A3 at 100% Actual Size",
        (rx2 + mm_to_px(4), sy2 - mm_to_px(5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    pdf_path = "assets/smarttrace_220x220_sheet_A3.pdf"
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(pdf_path, "PDF", resolution=DPI)
    print(f"[OK] Saved 220x220 mm workspace sheet -> {pdf_path}")

if __name__ == "__main__":
    generate_220x220_sheet()