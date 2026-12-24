"""The computer side (today a Mac, later a Snapdragon in the pocket).

    python -m arglass.compute --port 5599

Waits for the glasses to connect. First message: the rig calibration. Then, per frame: three
JPEGs in, a list of overlays per eye out. Knows nothing about the simulator: real cameras can
feed it the same messages.
"""
import argparse
import socket
import time

import cv2
import numpy as np

from arglass import display, guidance, link, perception
from arglass.rig import Rig


def process(blobs, rig):
    """One frame: JPEG blobs -> (overlays per eye, objects, stage timings in ms)."""
    t0 = time.perf_counter()
    left = cv2.imdecode(np.frombuffer(blobs["stereo_l"], np.uint8), cv2.IMREAD_GRAYSCALE)
    right = cv2.imdecode(np.frombuffer(blobs["stereo_r"], np.uint8), cv2.IMREAD_GRAYSCALE)
    colour = cv2.imdecode(np.frombuffer(blobs["rgb"], np.uint8), cv2.IMREAD_COLOR)
    t1 = time.perf_counter()
    cloud = perception.depth(left, right, rig)
    t2 = time.perf_counter()
    objects = perception.locate(perception.detect(colour), cloud, rig)
    t3 = time.perf_counter()
    result = display.overlays(objects, rig)
    t4 = time.perf_counter()
    ms = dict(decode=(t1 - t0) * 1e3, depth=(t2 - t1) * 1e3, detect=(t3 - t2) * 1e3, project=(t4 - t3) * 1e3)
    return result, objects, ms


def serve(port):
    with socket.create_server(("127.0.0.1", port)) as server:
        conn, _ = server.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            meta, _, _ = link.recv(conn)
            rig = Rig.from_json(meta["rig"])
            task = guidance.Task(meta["task"]) if meta.get("task") else None
            while True:
                try:
                    meta, blobs, _ = link.recv(conn)
                except ConnectionError:
                    return
                if meta.get("bye"):
                    return
                result, objects, ms = process(blobs, rig)
                extra = {}
                if meta.get("debug"):  # a small picture of the depth map, for the viewer only
                    left = cv2.imdecode(np.frombuffer(blobs["stereo_l"], np.uint8), cv2.IMREAD_GRAYSCALE)
                    right = cv2.imdecode(np.frombuffer(blobs["stereo_r"], np.uint8), cv2.IMREAD_GRAYSCALE)
                    z = perception.depth(left, right, rig)[:, :, 2]
                    near = np.clip(255 * (1 - (np.nan_to_num(z, nan=3.0) - 0.3) / 2.7), 0, 255).astype(np.uint8)
                    picture = cv2.applyColorMap(near, cv2.COLORMAP_TURBO)
                    picture[~np.isfinite(z)] = 0
                    extra["depth"] = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                guide = display.annotate(task.update(objects), rig) if task else {}
                state = dict(step=task.index, done=task.done) if task else {}
                result = {eye: [b for b in boxes if b["label"] != "hand"] for eye, boxes in result.items()}
                link.send(conn, dict(frame=meta["frame"], sent=meta["sent"], overlays=result, objects=objects, ms=ms, guide=guide, task=state), extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5599)
    serve(parser.parse_args().port)
