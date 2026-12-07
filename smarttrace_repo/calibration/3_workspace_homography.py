import cv2
import numpy as np
import yaml

with open("config/settings.yaml", "r") as f:
    cfg = yaml.safe_load(f)

# Load intrinsic calibration
calib = np.load(cfg["calibration"]["intrinsic_file"])
mtx = calib["camera_matrix"]
dist = calib["dist_coeffs"]

W_MM = cfg["workspace"]["width_mm"]
H_MM = cfg["workspace"]["height_mm"]
CORNER_IDS = cfg["workspace"]["corner_ids"]  # [0, 1, 2, 3]
OUT_H_FILE = cfg["calibration"]["homography_file"]

# Real-world stage coordinates (in mm) corresponding to IDs [0, 1, 2, 3]
WORLD_CORNERS = {
    CORNER_IDS[0]: [0.0, 0.0],
    CORNER_IDS[1]: [W_MM, 0.0],
    CORNER_IDS[2]: [W_MM, H_MM],
    CORNER_IDS[3]: [0.0, H_MM],
}

# Setup ArUco detector (OpenCV 4.7+ / 5.x compatible)
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

cap = cv2.VideoCapture(cfg["camera"]["index"], cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
cap.set(cv2.CAP_PROP_AUTOFOCUS, cfg["camera"]["autofocus"])

w, h = cfg["camera"]["width"], cfg["camera"]["height"]
new_mtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

print("Place ArUco IDs 0, 1, 2, 3 at the 4 corners of your 300x300 mm workspace.")
print("Press [S] when all 4 corners are locked (green) to save Homography | Press [Q] to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Undistort frame using intrinsic parameters
    undist = cv2.undistort(frame, mtx, dist, None, new_mtx)

    # 2. Detect ArUco markers
    corners, ids, _ = detector.detectMarkers(undist)
    detected_centers = {}

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(undist, corners, ids)
        for corner, marker_id in zip(corners, ids.flatten()):
            if marker_id in WORLD_CORNERS:
                center_px = corner[0].mean(axis=0)
                detected_centers[int(marker_id)] = center_px
                cx, cy = int(center_px[0]), int(center_px[1])
                cv2.circle(undist, (cx, cy), 6, (0, 255, 0), -1)

    all_found = len(detected_centers) == 4
    status_text = (
        "ALL 4 CORNERS LOCKED - Press [S] to save Homography"
        if all_found
        else f"Detected {len(detected_centers)}/4 corners: {sorted(detected_centers.keys())}"
    )
    color = (0, 220, 0) if all_found else (0, 165, 255)
    cv2.putText(undist, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    # Draw workspace boundary polygon if all 4 found
    if all_found:
        poly = np.array([detected_centers[cid] for cid in CORNER_IDS], dtype=np.int32)
        cv2.polylines(undist, [poly], isClosed=True, color=(255, 200, 0), thickness=2)

    cv2.imshow("SmartTrace - Step 2: Workspace Homography Calibration", undist)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("s") and all_found:
        src_pts = np.array([detected_centers[cid] for cid in CORNER_IDS], dtype=np.float32)
        dst_pts = np.array([WORLD_CORNERS[cid] for cid in CORNER_IDS], dtype=np.float32)

        H, status = cv2.findHomography(src_pts, dst_pts)
        np.savez(OUT_H_FILE, H=H, src_pts=src_pts, dst_pts=dst_pts)
        print("\n=== Workspace Homography Saved ===")
        print(f"Homography Matrix (H):\n{H}")
        print(f"[OK] Saved -> {OUT_H_FILE}")
        break
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()