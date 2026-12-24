"""Live video from the ESP32-P4 camera over the serial cable, shown in the browser.

    uv run python tools/p4_stream.py /dev/cu.usbmodemXXXX      # then open http://localhost:8080
    uv run python -m tools.p4_stream /dev/cu.usbmodemXXXX --hands 60   # + colour fix, hands and people

Firmware: firmware/p4_cam_serial. Frames arrive as "@@FR" + 4-byte little-endian length + JPEG at
4 Mbaud and are passed on untouched as MJPEG. `--check N` reads N frames, prints the rate and
saves the last one to out/p4_stream.jpg instead of serving.
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import serial

OUT = Path(__file__).resolve().parents[1] / "out"
MAGIC = b"@@FR"
latest = None
fresh = threading.Condition()


def frames(port, baud):
    """Yield whole JPEG pictures, for ever. A damaged one is skipped; a silent board is reset; an unplugged one is waited for."""
    while True:
        try:
            yield from _frames(port, baud)
        except (serial.SerialException, OSError) as problem:
            print(f"{port}: {problem}; retrying", flush=True)
            time.sleep(1)


def _reset(link):
    link.dtr = False  # pulse EN through the USB bridge: the board boots, then switches to `baud`
    link.rts = True
    time.sleep(0.15)
    link.rts = False


def _frames(port, baud):
    link = serial.Serial(port, baud, timeout=2)
    _reset(link)
    buffer, silent = b"", 0
    while True:
        chunk = link.read(max(4096, link.in_waiting))
        if not chunk:
            silent += 1
            if silent % 3 == 0:  # 6 s: booting and starting the camera takes a few seconds, do not interrupt it
                print(f"{port}: no data for 6 s, resetting the board", flush=True)
                _reset(link)
            continue
        silent = 0
        buffer += chunk
        newest = None  # when the reader is slower than the board, only the newest picture is worth showing
        while True:
            start = buffer.find(MAGIC)
            if start < 0:
                buffer = buffer[-3:]  # keep a possible split marker
                break
            if len(buffer) < start + 8:
                break
            size = int.from_bytes(buffer[start + 4:start + 8], "little")
            if not 0 < size < 2_000_000:  # the marker was inside boot text or a damaged picture
                buffer = buffer[start + 4:]
                continue
            if len(buffer) < start + 8 + size:
                break
            jpeg = buffer[start + 8:start + 8 + size]
            buffer = buffer[start + 8 + size:]
            if jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9":
                newest = jpeg
        if newest:
            yield newest


def pump(port, baud, fov=0, rotate=0):
    """fov > 0: fix the colour, find hands and people. Left half: camera + overlay. Right half: the overlay alone on
    black, which is what the see-through display shows (black = transparent). fov = lens horizontal field of view, a guess."""
    global latest
    if fov:
        import cv2
        import numpy as np
        from arglass import hands
        tracker, crowd, clock = hands.Hands(), hands.People(), time.time()
    for jpeg in frames(port, baud):
        if fov:
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            if rotate:  # the models only recognise upright hands and people
                image = cv2.rotate(image, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate])
            image = hands.white_balance(image)
            found = tracker.find(image, hands.intrinsics(image.shape[1], image.shape[0], fov))
            people = crowd.find(image)
            layer = hands.draw(hands.draw_people(np.zeros_like(image), people), found)
            rate, clock = 1 / max(time.time() - clock, 1e-3), time.time()
            cv2.putText(layer, f"hands {len(found)}   people {len(people)}   {rate:.0f} fps", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            jpeg = cv2.imencode(".jpg", np.hstack([cv2.add(image, layer), layer]))[1].tobytes()
        with fresh:
            latest = jpeg
            fresh.notify_all()


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.path.startswith("/video"):  # a page around the video, so the tab reconnects by itself when this program restarts
            page = (b"<body style='margin:0;background:#000'><img id=v src=/video style='width:100%'><script>"
                    b"v.onerror=()=>setTimeout(()=>v.src='/video?'+Date.now(),1000)</script>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with fresh:
                    fresh.wait()
                    jpeg = latest
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n")
        except OSError:
            pass  # browser tab closed

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port")
    parser.add_argument("--baud", type=int, default=4_000_000)
    parser.add_argument("--http", type=int, default=8080)
    parser.add_argument("--hands", type=float, default=0, metavar="FOV", help="track hands; value = lens horizontal field of view in degrees, e.g. 60")
    parser.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270), help="turn the picture upright, degrees clockwise")
    parser.add_argument("--check", type=int, default=0)
    args = parser.parse_args()
    if args.check:
        started, total, jpeg = None, 0, b""
        for count, jpeg in enumerate(frames(args.port, args.baud)):
            started = started or time.time()  # clock starts at the first frame, after boot
            total += len(jpeg)
            if count == args.check:
                break
        seconds = time.time() - started
        OUT.mkdir(exist_ok=True)
        (OUT / "p4_stream.jpg").write_bytes(jpeg)
        print(f"{args.check} frames in {seconds:.1f} s = {args.check / seconds:.1f} fps, {total / (args.check + 1) / 1024:.0f} kB each, {total / seconds / 1024:.0f} kB/s")
    else:
        server = ThreadingHTTPServer(("127.0.0.1", args.http), Page)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"http://localhost:{args.http}")
        pump(args.port, args.baud, args.hands, args.rotate)  # in the main thread: a missing or unplugged board ends the program
