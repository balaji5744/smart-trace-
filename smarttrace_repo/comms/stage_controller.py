import socket
import time
import serial

class MKSDLC32Controller:
    def __init__(self, cfg):
        self.mode = cfg["comms"]["stage_mode"].lower()
        self.feed_rate = cfg["comms"]["feed_rate"]
        self.conn = None

        if self.mode == "wifi":
            ip = cfg["comms"]["stage_wifi_ip"]
            port = cfg["comms"]["stage_wifi_port"]
            self.conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.conn.settimeout(5.0)
            self.conn.connect((ip, port))
            print(f"[STAGE] Connected to MKS DLC32 via Wi-Fi ({ip}:{port})")
        elif self.mode == "serial":
            port = cfg["comms"]["stage_serial_port"]
            baud = cfg["comms"]["stage_baud"]
            self.conn = serial.Serial(port, baud, timeout=2.0)
            time.sleep(2.0)
            print(f"[STAGE] Connected to MKS DLC32 via USB Serial ({port})")
        else:
            print("[STAGE] Running in DRY-RUN simulation mode (no hardware connected)")

    def send_gcode(self, cmd):
        line = (cmd.strip() + "\n").encode("utf-8")
        print(f"  >> G-CODE: {cmd.strip()}")
        if self.mode == "wifi":
            self.conn.sendall(line)
            time.sleep(0.05)
        elif self.mode == "serial":
            self.conn.write(line)
            self.conn.readline()

    def initialize_stage(self, home=False):
        self.send_gcode("G21")  # Millimeters
        self.send_gcode("G90")  # Absolute positioning
        if home:
            print("[STAGE] Homing axes ($H)...")
            self.send_gcode("$H")
            time.sleep(3.0)

    def move_to(self, x_mm, y_mm):
        self.send_gcode(f"G0 X{x_mm:.2f} Y{y_mm:.2f} F{self.feed_rate}")

    def close(self):
        if self.conn:
            self.conn.close()