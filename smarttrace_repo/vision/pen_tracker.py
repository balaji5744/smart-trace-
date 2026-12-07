from collections import deque
import cv2
import numpy as np


class SmartTraceVision:
    def __init__(self, cfg):
        self.cfg = cfg
        ws = cfg["workspace"]
        cal = cfg["calibration"]

        self.width_mm = float(ws["width_mm"])
        self.height_mm = float(ws["height_mm"])
        self.pen_id = int(ws["pen_marker_id"])
        self.toolhead_id = int(ws["toolhead_marker_id"])

        # Physical heights for exact perspective parallax removal
        self.pen_tip_height_mm = float(ws.get("pen_tip_height_mm", 42.5))
        self.camera_height_mm = float(ws.get("camera_height_mm", 400.0))

        # Load intrinsic camera calibration & 2D bed homography
        calib = np.load(cal["intrinsic_file"])
        self.K = calib["camera_matrix"]
        self.D = calib["dist_coeffs"]

        homog = np.load(cal["homography_file"])
        self.H = homog["H"]

        # Map camera optical center (cx, cy) onto bed coordinates to know where the lens sits above the bed
        cx_px, cy_px = float(self.K[0, 2]), float(self.K[1, 2])
        self.cam_nadir_mm = self._pixel_to_bed(cx_px, cy_px)

        # ArUco detector with sub-pixel corner refinement
        dict_name = getattr(cv2.aruco, ws["aruco_dict"])
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_name)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        # 8-frame moving average for sub-0.2 mm stability
        self.pen_history = deque(maxlen=8)

    def is_within_bounds(self, x_mm, y_mm):
        return (0.0 <= x_mm <= self.width_mm) and (0.0 <= y_mm <= self.height_mm)

    def _pixel_to_bed(self, u, v):
        pt = np.array([[[float(u), float(v)]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H).reshape(2)
        return float(mapped[0]), float(mapped[1])

    def process_frame(self, frame):
        undist = cv2.undistort(frame, self.K, self.D)
        gray = cv2.cvtColor(undist, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = self.detector.detectMarkers(gray)
        pen_mm = None
        toolhead_mm = None

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(undist, corners, ids)

            for i, marker_id in enumerate(ids.flatten()):
                img_corners = corners[i].reshape(4, 2).astype(np.float32)
                cu, cv = img_corners.mean(axis=0)

                if marker_id == self.pen_id:
                    # 1. Map tag center onto bed plane
                    tag_x, tag_y = self._pixel_to_bed(cu, cv)

                    # 2. Subtract exact camera-ray parallax caused by pen_tip_height_mm
                    scale = self.pen_tip_height_mm / self.camera_height_mm
                    tip_x = tag_x - scale * (tag_x - self.cam_nadir_mm[0])
                    tip_y = tag_y - scale * (tag_y - self.cam_nadir_mm[1])

                    self.pen_history.append((tip_x, tip_y))
                    avg_x = float(np.mean([p[0] for p in self.pen_history]))
                    avg_y = float(np.mean([p[1] for p in self.pen_history]))
                    pen_mm = (avg_x, avg_y)

                    color = (0, 255, 0) if self.is_within_bounds(avg_x, avg_y) else (0, 0, 255)
                    cv2.circle(undist, (int(round(cu)), int(round(cv))), 5, color, -1)
                    cv2.putText(
                        undist,
                        f"PEN: ({avg_x:.1f}, {avg_y:.1f}) mm",
                        (int(round(cu)) + 12, int(round(cv)) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )

                elif marker_id == self.toolhead_id:
                    toolhead_mm = self._pixel_to_bed(cu, cv)
                    cv2.circle(undist, (int(round(cu)), int(round(cv))), 6, (255, 0, 255), -1)
        else:
            self.pen_history.clear()

        return undist, pen_mm, toolhead_mm