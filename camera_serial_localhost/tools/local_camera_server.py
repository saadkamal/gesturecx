#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import serial
import threading
import time
from typing import Optional


INDEX_HTML = """<!doctype html>
<html>
  <head>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>ESP32 USB Camera</title>
    <style>
      body { margin: 0; font-family: system-ui, sans-serif; background: #111; color: #fff; text-align: center; }
      main { max-width: 720px; margin: 0 auto; padding: 24px; }
      img { width: 100%; max-width: 640px; border-radius: 12px; background: #222; }
      .muted { color: #aaa; }
    </style>
  </head>
  <body>
    <main>
      <h1>ESP32 USB Camera</h1>
      <p class="muted">Frames are coming over the USB serial cable, served by this laptop.</p>
      <img src="/stream" alt="ESP32 camera stream">
      <p><a href="/jpg">Open one still image</a></p>
    </main>
  </body>
</html>
"""


class Esp32Camera:
    """Single serial reader with a cached latest frame for concurrent HTTP clients."""

    def __init__(self, port: str, baud: int, poll_interval: float = 0.12):
        self.lock = threading.Lock()
        self.serial = serial.Serial(port, baud, timeout=30, write_timeout=5)
        self.serial.setDTR(False)
        self.serial.setRTS(False)
        time.sleep(2)
        self.serial.reset_input_buffer()
        self.poll_interval = poll_interval
        self.latest_jpeg: Optional[bytes] = None
        self.latest_error: Optional[str] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll_loop, name="esp32-camera-poll", daemon=True)
        self._thread.start()

    def _readline(self) -> bytes:
        line = self.serial.readline()
        if not line:
            raise RuntimeError("Timed out waiting for ESP32 response")
        return line.rstrip(b"\r\n")

    def _capture_once(self) -> bytes:
        with self.lock:
            self.serial.reset_input_buffer()
            self.serial.write(b"FRAME\n")
            self.serial.flush()

            deadline = time.time() + 60
            while time.time() < deadline:
                line = self._readline()
                if line.startswith(b"READY"):
                    continue
                if line.startswith(b"ERR"):
                    raise RuntimeError(line.decode("utf-8", errors="replace"))
                if line.startswith(b"FRAME "):
                    length = int(line.split()[1])
                    jpeg = self.serial.read(length)
                    if len(jpeg) != length:
                        raise RuntimeError(f"Incomplete JPEG: got {len(jpeg)} of {length} bytes")
                    end = self._readline()
                    if end == b"":
                        end = self._readline()
                    if end != b"END":
                        raise RuntimeError(f"Bad frame terminator: {end!r}")
                    return jpeg

            raise RuntimeError("ESP32 did not send a frame")

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                jpeg = self._capture_once()
                self.latest_jpeg = jpeg
                self.latest_error = None
            except Exception as exc:
                self.latest_error = str(exc)
                print(f"capture error: {exc}")
            self._stop.wait(self.poll_interval)

    def get_jpeg(self, wait_seconds: float = 8.0) -> bytes:
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            if self.latest_jpeg:
                return self.latest_jpeg
            if self.latest_error and self.latest_jpeg is None:
                raise RuntimeError(self.latest_error)
            time.sleep(0.05)
        if self.latest_error:
            raise RuntimeError(self.latest_error)
        raise RuntimeError("No camera frame yet (is ESP32 firmware running?)")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)
        self.serial.close()


def make_handler(camera: Esp32Camera):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/jpg":
                self._send_jpg()
                return

            if self.path == "/stream":
                self._send_stream()
                return

            self.send_error(404)

        def _send_jpg(self):
            try:
                jpeg = camera.get_jpeg()
            except Exception as exc:
                self.send_error(503, str(exc))
                return

            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpeg)

        def _send_stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            while True:
                try:
                    jpeg = camera.get_jpeg(wait_seconds=2.0)
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.12)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    print(f"stream error: {exc}")
                    time.sleep(0.5)

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} - {fmt % args}")

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Serve ESP32 camera frames from USB serial on localhost.")
    parser.add_argument("--port", default="/dev/cu.usbserial-11230")
    parser.add_argument("--baud", type=int, default=460800)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=8000)
    args = parser.parse_args()

    camera = Esp32Camera(args.port, args.baud)
    server = ThreadingHTTPServer((args.host, args.http_port), make_handler(camera))
    print(f"Open http://{args.host}:{args.http_port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping.")
    finally:
        camera.close()


if __name__ == "__main__":
    main()
