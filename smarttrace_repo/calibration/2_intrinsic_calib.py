import glob
import cv2
import numpy as np
import yaml

with open("config/settings.yaml", "r") as f:
    cfg = yaml.safe_load(f)

ROWS = cfg["calibration"]["chessboard_rows"]
COLS = cfg["calibration"]["chessboard_cols"]
SQ_SIZE = cfg["calibration"]["square_size_mm"]
IMG_DIR = cfg["calibration"]["calib_images_dir"]
OUT_FILE = cfg["calibration"]["intrinsic_file"]

# Prepare 3D object points: (0,0,0), (24,0,0), (48,0,0)...
objp = np.zeros((ROWS * COLS, 3), np.float32)
objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQ_SIZE

objpoints = []  # 3D world points
imgpoints = []  # 2D image plane points

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
images = sorted(glob.glob(f"{IMG_DIR}/*.png"))

if len(images) < 10:
    raise RuntimeError(f"Found only {len(images)} images in {IMG_DIR}. Capture at least 10-15 first!")

img_shape = None
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_shape = gray.shape[::-1]

    found, corners = cv2.findChessboardCorners(gray, (COLS, ROWS), None)
    if found:
        objpoints.append(objp)
        corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners_sub)

print(f"Calibrating using {len(objpoints)} valid checkerboard images...")
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, img_shape, None, None
)

# Compute mean reprojection error (compatible with OpenCV 4.x and 5.x)
total_error = 0.0
for i in range(len(objpoints)):
    imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
    pts_detected = np.asarray(imgpoints[i], dtype=np.float32).reshape(-1, 2)
    pts_projected = np.asarray(imgpoints2, dtype=np.float32).reshape(-1, 2)
    error = np.mean(np.linalg.norm(pts_detected - pts_projected, axis=1))
    total_error += error
mean_error = total_error / len(objpoints)

print("\n=== Intrinsic Calibration Complete ===")
print(f"Reprojection Error: {mean_error:.4f} pixels (Target < 0.30 px)")
print(f"Camera Matrix (K):\n{mtx}")
print(f"Distortion Coeffs (D):\n{dist.ravel()}")

np.savez(OUT_FILE, camera_matrix=mtx, dist_coeffs=dist, reprojection_error=mean_error)
print(f"[OK] Saved calibration parameters -> {OUT_FILE}")

# Visual verification on the first image
sample = cv2.imread(images[0])
h, w = sample.shape[:2]
new_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
undistorted = cv2.undistort(sample, mtx, dist, None, new_mtx)

comparison = np.hstack((cv2.resize(sample, (640, 360)), cv2.resize(undistorted, (640, 360))))
cv2.imshow("Left: Raw Distorted | Right: Undistorted (Press any key)", comparison)
cv2.waitKey(0)
cv2.destroyAllWindows()