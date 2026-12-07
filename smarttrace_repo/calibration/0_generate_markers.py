import os
import cv2
import numpy as np
from PIL import Image

os.makedirs("assets", exist_ok=True)

# Exact A4 sheet dimensions at 300 DPI (1 inch = 25.4 mm)
DPI = 300
A4_W_MM, A4_H_MM = 210.0, 297.0
A4_W_PX = int(round(A4_W_MM / 25.4 * DPI))  # 2480 px
A4_H_PX = int(round(A4_H_MM / 25.4 * DPI))  # 3508 px

def mm_to_px(mm):
    return int(round(mm / 25.4 * DPI))

def generate_exact_aruco_pdf(
    corner_tag_mm=25.0,
    pen_tag_mm=16.0,
    board_w_mm=220.0,
    board_h_mm=220.0,
):
    """
    Generates a 300-DPI A4 PDF with exact physical millimeter dimensions:
      - IDs 0, 1, 2, 3: 25.0 x 25.0 mm (Bed Corners)
      - IDs 4, 5:       16.0 x 16.0 mm (Pen Tip & Toolhead)
    Includes dashed cut boxes and center alignment ticks.
    """
    canvas = np.ones((A4_H_PX, A4_W_PX, 3), dtype=np.uint8) * 255
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    markers = [
        {"id": 0, "size_mm": corner_tag_mm, "label": "ID 0: Bed (0, 0)"},
        {"id": 1, "size_mm": corner_tag_mm, "label": f"ID 1: Bed ({int(board_w_mm)}, 0)"},
        {"id": 2, "size_mm": corner_tag_mm, "label": f"ID 2: Bed ({int(board_w_mm)}, {int(board_h_mm)})"},
        {"id": 3, "size_mm": corner_tag_mm, "label": f"ID 3: Bed (0, {int(board_h_mm)})"},
        {"id": 4, "size_mm": pen_tag_mm,    "label": "ID 4: PEN TIP"},
        {"id": 5, "size_mm": pen_tag_mm,    "label": "ID 5: TOOLHEAD"},
    ]

    # Header instructions on page
    cv2.putText(
        canvas,
        f"SmartTrace Exact-Scale ArUco Sheet (Print A4 at 100% / Actual Size)",
        (mm_to_px(18), mm_to_px(20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Corner Tags (ID 0-3): {corner_tag_mm:.1f}x{corner_tag_mm:.1f} mm | Pen/Tool (ID 4-5): {pen_tag_mm:.1f}x{pen_tag_mm:.1f} mm",
        (mm_to_px(18), mm_to_px(29)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )

    # 2 columns x 3 rows grid on A4
    col_centers_mm = [60.0, 150.0]
    row_centers_mm = [75.0, 160.0, 245.0]

    for idx, item in enumerate(markers):
        r = idx // 2
        c = idx % 2
        cx = mm_to_px(col_centers_mm[c])
        cy = mm_to_px(row_centers_mm[r])

        tag_px = mm_to_px(item["size_mm"])
        # Ensure tag_px is divisible by 6 (DICT_4X4 has 6x6 cells) for razor-sharp edges
        tag_px = (tag_px // 6) * 6

        marker_gray = cv2.aruco.generateImageMarker(aruco_dict, item["id"], tag_px)
        marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)

        x1 = cx - tag_px // 2
        y1 = cy - tag_px // 2
        x2 = x1 + tag_px
        y2 = y1 + tag_px
        canvas[y1:y2, x1:x2] = marker_bgr

        # White quiet-zone border + cut guide box (+6 mm margin on each side)
        pad_px = mm_to_px(6.0)
        bx1, by1, bx2, by2 = x1 - pad_px, y1 - pad_px, x2 + pad_px, y2 + pad_px
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (160, 160, 160), 2)

        # Tiny center alignment ticks on the outer cut box (helps align center to board corner)
        tick = mm_to_px(2.5)
        cv2.line(canvas, (cx, by1 - tick), (cx, by1 + tick), (0, 0, 255), 2)
        cv2.line(canvas, (cx, by2 - tick), (cx, by2 + tick), (0, 0, 255), 2)
        cv2.line(canvas, (bx1 - tick, cy), (bx1 + tick, cy), (0, 0, 255), 2)
        cv2.line(canvas, (bx2 - tick, cy), (bx2 + tick, cy), (0, 0, 255), 2)

        # Label below cut box
        label_text = f"{item['label']} [{item['size_mm']:.0f}mm]"
        (tw, _), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        cv2.putText(
            canvas,
            label_text,
            (cx - tw // 2, by2 + mm_to_px(9)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    # 50 mm Calibration Ruler Bar at the bottom so you can verify print scale with a ruler
    rx1, ry1 = mm_to_px(55), mm_to_px(282)
    rx2, ry2 = rx1 + mm_to_px(50.0), ry1 + mm_to_px(3.0)
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        "Scale Check: This bar MUST measure exactly 50 mm (5.0 cm) when printed",
        (rx1, ry1 - mm_to_px(2.5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    # Save as both exact-DPI PNG and A4 PDF
    png_path = "assets/aruco_exact_A4_300dpi.png"
    pdf_path = "assets/aruco_exact_A4_300dpi.pdf"

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pil_img.save(png_path, dpi=(DPI, DPI))
    pil_img.save(pdf_path, "PDF", resolution=DPI)

    print(f"[OK] Saved exact-dimension A4 PDF -> {pdf_path}")
    print(f"[OK] Saved exact-dimension A4 PNG -> {png_path}")

if __name__ == "__main__":
    generate_exact_aruco_pdf(
        corner_tag_mm=25.0,
        pen_tag_mm=16.0,
        board_w_mm=220.0,
        board_h_mm=220.0,
    )