import socket

class WirelessPenListener:
    def __init__(self, ip="0.0.0.0", port=5005):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((ip, port))
        self.sock.setblocking(False)
        print(f"[PEN] Listening for wireless pen UDP packets on {ip}:{port}")

    def poll_trigger(self):
        """Returns True if a button-press packet arrived; sends ACK back to pen."""
        try:
            data, addr = self.sock.recvfrom(1024)
            msg = data.decode("utf-8", errors="ignore").strip()
            if msg:
                self.sock.sendto(b"ACK", addr)
                return True
        except BlockingIOError:
            pass
        return False

    def close(self):
        self.sock.close()