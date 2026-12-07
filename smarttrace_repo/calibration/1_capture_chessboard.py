import os
import cv2
import yaml

with open("config/settings.yaml", "r") as f:
    cfg = yaml.safe_load(f)

save_dir = cfg["calibration"]["calib_images_dir"]
os.makedirs(save_dir, exist_ok=True)

ROWS = cfg["calibration"]["chessboard_rows"]
COLS = cfg["calibration"]["chessboard_cols"]

cap = cv2.VideoCapture(cfg["camera"]["index"], cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
cap.set(cv2.CAP_PROP_AUTOFOCUS, cfg["camera"]["autofocus"])

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Webcam initialized at: {actual_w}x{actual_h}")

count = 0
print("Capture 15 frames covering: Top-Left, Top-Right, Bottom-Left, Bottom-Right, Center, and 30-45 deg tilts.")
print("Press [SPACE] to save | Press [Q] to finish.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Could not read from Logitech webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, (COLS, ROWS), None)

    display = frame.copy()
    if found:
        cv2.drawChessboardCorners(display, (COLS, ROWS), corners, found)
        cv2.putText(display, "READY - Press SPACE to capture", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
    else:
        cv2.putText(display, "Searching for 9x6 checkerboard...", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(display, f"Captured: {count}/15 | Res: {actual_w}x{actual_h}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 200, 0), 2)
    cv2.imshow("SmartTrace - Step 1: Capture Calibration Frames", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(" ") and found:
        filename = os.path.join(save_dir, f"calib_{count:02d}.png")
        cv2.imwrite(filename, frame)
        count += 1
        print(f"[SAVED] {filename}")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()