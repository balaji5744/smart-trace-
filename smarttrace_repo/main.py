import time
import cv2
import numpy as np
import yaml
from vision.pen_tracker import SmartTraceVision
from comms.pen_listener import WirelessPenListener
from comms.stage_controller import MKSDLC32Controller

with open("config/settings.yaml", "r") as f:
    cfg = yaml.safe_load(f)

vision = SmartTraceVision(cfg)
pen_udp = WirelessPenListener(cfg["comms"]["pen_udp_ip"], cfg["comms"]["pen_udp_port"])

# Set stage_mode in settings.yaml to "dry" if MKS DLC32 isn't powered on yet
stage = MKSDLC32Controller(cfg)
stage.initialize_stage(home=False)

cap = cv2.VideoCapture(cfg["camera"]["index"], cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
cap.set(cv2.CAP_PROP_AUTOFOCUS, cfg["camera"]["autofocus"])

captured_points = []
print("\n=== SmartTrace Active ===")
print("Controls: Pen Button (or [C] key) = Capture Point | [E] = Execute Sequence | [R] = Reset | [Q] = Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    undist, pen_mm, toolhead_mm = vision.process_frame(frame)
    key = cv2.waitKey(1) & 0xFF

    # Trigger capture from wireless pen UDP OR keyboard 'C' fallback
    triggered = pen_udp.poll_trigger() or (key == ord("c"))
    if triggered:
        t0 = time.perf_counter()
        if pen_mm is not None and vision.is_within_bounds(*pen_mm):
            captured_points.append(pen_mm)
            latency_ms = (time.perf_counter() - t0) * 1000
            print(f"[CAPTURED #{len(captured_points)}] X={pen_mm[0]:.2f} mm, Y={pen_mm[1]:.2f} mm ({latency_ms:.1f} ms)")
        else:
            print("[WARN] Capture ignored: Pen marker not visible or outside 300x300 mm workspace.")

    # Draw captured points overlay
    cv2.putText(undist, f"Captured Points: {len(captured_points)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    for idx, (px, py) in enumerate(captured_points, start=1):
        cv2.putText(undist, f"P{idx}: ({px:.1f}, {py:.1f})", (20, 45 + idx * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.imshow("SmartTrace - Operator Console", undist)

    if key == ord("e") and captured_points:
        print("\n=== Executing Captured Point Sequence ===")
        errors = []
        for idx, (cx, cy) in enumerate(captured_points, start=1):
            print(f"Moving to P{idx}: ({cx:.2f}, {cy:.2f}) mm")
            stage.move_to(cx, cy)
            time.sleep(1.5)  # Wait for stage settle

            # Optional closed-loop vision check if Toolhead ID 5 is visible
            ret_v, frame_v = cap.read()
            if ret_v:
                _, _, actual_mm = vision.process_frame(frame_v)
                if actual_mm is not None:
                    err = np.hypot(cx - actual_mm[0], cy - actual_mm[1])
                    errors.append(err)
                    print(f"  -> Measured: ({actual_mm[0]:.2f}, {actual_mm[1]:.2f}) mm | Error: {err:.2f} mm")

        if errors:
            print(f"Summary -> Mean Error: {np.mean(errors):.2f} mm | Max Error: {np.max(errors):.2f} mm")

    elif key == ord("r"):
        captured_points.clear()
        print("[RESET] Cleared point list.")
    elif key == ord("q"):
        break

cap.release()
pen_udp.close()
stage.close()
cv2.destroyAllWindows()