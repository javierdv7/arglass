"""Receive pictures from the ESP32-P4 camera test firmware over the serial cable.

    uv run python tools/p4_grab.py /dev/cu.usbmodemXXXX --count 3

Firmware: ~/esp/ESP32-P4-Platform/examples/esp-idf/90_cam_serial. Saves out/p4_N.jpg and prints
size, brightness and how long each transfer took. Everything else the board prints is echoed, so
boot errors (camera not found, I2C failure) are visible here.
"""
import argparse
import base64
import re
import time
from pathlib import Path

import cv2
import numpy as np
import serial

OUT = Path(__file__).resolve().parents[1] / "out"
BASE64_LINE = re.compile(r"[A-Za-z0-9+/]{1,76}={0,2}")


def grab(port, count=3, timeout=120, reset=True, baud=115200):
    link = serial.Serial(port, baud, timeout=1)
    if reset:  # pulse EN through the USB bridge so we see the boot log
        link.dtr = False
        link.rts = True
        time.sleep(0.15)
        link.rts = False
    OUT.mkdir(exist_ok=True)
    saved, lines, header, started, deadline = [], [], None, 0.0, time.time() + timeout
    while len(saved) < count and time.time() < deadline:
        line = link.readline().decode("ascii", "replace").strip()
        if line.startswith("@@JPEG"):
            _, size, width, height = line.split()
            header, lines, started = (int(size), int(width), int(height)), [], time.time()
        elif line == "@@END" and header:
            try:
                data = base64.b64decode("".join(lines))
            except ValueError:
                data = b""
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if len(data) == header[0] else None
            if image is None:  # a byte was lost on the wire: skip it, the board sends another in 2 s
                print(f"  dropped a damaged picture ({len(data)} of {header[0]} bytes)")
                header = None
                continue
            path = OUT / f"p4_{len(saved)}.jpg"
            path.write_bytes(data)
            brightness = float(image.mean())
            print(f"picture {len(saved)}: {header[1]}x{header[2]}, {len(data) / 1024:.0f} kB, sent in {time.time() - started:.1f} s, "
                  f"mean brightness {brightness:.0f}/255 -> {path}")
            saved.append((path, True, brightness))
            header = None
        elif header:
            if BASE64_LINE.fullmatch(line):  # anything else is a log line that landed in the middle
                lines.append(line)
        elif line:
            print("  board:", line[:160])
    link.close()
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()
    if not grab(args.port, args.count, baud=args.baud):
        raise SystemExit("no picture received: read the board lines above")
