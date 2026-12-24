"""Run the whole loop: simulated glasses -> socket -> compute -> socket -> what each eye sees.

    uv run python -m sim.run                       # 150 frames: a guided 3-step task done by a simulated hand
    uv run python -m sim.run --video               # also writes out/loop.mp4

Writes out/frame_XXX.png (left eye | right eye as the wearer would see them, then the camera
images and the computed depth) and prints link, accuracy and task numbers.
"""
import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from arglass import link
from sim.world import HAND_REST, OBJECTS, World

OUT = Path(__file__).resolve().parents[1] / "out"
BGR = {"red": (60, 60, 255), "green": (80, 230, 80), "blue": (255, 140, 60), "yellow": (40, 230, 240),
       "target": (60, 220, 255), "done": (90, 240, 90), "hand": (255, 120, 255), "white": (255, 255, 255)}
TASK = [("red", "Pick up the RED part"), ("green", "Check the GREEN valve"), ("blue", "Tighten the BLUE cap")]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def connect(port, tries=100):
    for _ in range(tries):
        try:
            sock = socket.create_connection(("127.0.0.1", port))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("compute process did not start")


def hand_path(frames):
    """Fingertip positions: rest -> just above each task object in turn, pausing on each."""
    stops = [np.array(HAND_REST)] + [np.array(OBJECTS[label][2]) + (-0.015, 0, 0.065) for label, _ in TASK]
    per = frames // len(TASK)
    path = []
    for a, b in zip(stops, stops[1:]):
        move = int(per * 0.6)
        path += [a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * k / move)) for k in range(move)] + [b] * (per - move)
    return path + [stops[-1]] * (frames - len(path))


def eye_view(world, eye, boxes, guide):
    """The real scene as that eye sees it, with the display's light added on top. Black adds nothing: OLED black is transparent."""
    scene = cv2.cvtColor(world.render(eye), cv2.COLOR_RGB2BGR)
    layer = np.zeros_like(scene)
    for item in boxes:
        u0, v0, u1, v1 = (int(round(c)) for c in item["box"])
        cv2.rectangle(layer, (u0, v0), (u1, v1), BGR[item["label"]], 1)
    for item in guide:
        colour = BGR[item["colour"]]
        (u, v), (u2, v2) = (int(round(c)) for c in item["uv"]), (int(round(c)) for c in item["uv2"])
        if item["kind"] == "hand":
            cv2.circle(layer, (u, v), 14, colour, 2)
        elif item["kind"] == "target":
            cv2.circle(layer, (u, v), 26, colour, 2)
            cv2.circle(layer, (u, v), 3, colour, -1)
        elif item["kind"] == "arrow":
            cv2.arrowedLine(layer, (u, v), (u2, v2), colour, 2, cv2.LINE_AA, tipLength=0.08)
        elif item["kind"] == "tick":
            cv2.polylines(layer, [np.array([(u - 10, v), (u - 3, v + 8), (u + 12, v - 10)])], False, colour, 3, cv2.LINE_AA)
        elif item["kind"] == "panel":
            width = max(cv2.getTextSize(t, FONT, 0.55, 1)[0][0] for t in item["text"]) + 16
            height = 22 * len(item["text"]) + 8
            x, y = u - width // 2, v - height
            cv2.rectangle(layer, (x, y), (x + width, y + height), colour, 1)  # outline only: a filled dark panel would be invisible
            for k, text in enumerate(item["text"]):
                cv2.putText(layer, text, (x + 8, y + 20 + 22 * k), FONT, 0.55, colour, 1, cv2.LINE_AA)
    return cv2.add(scene, layer)


def run(frames=150, jpeg=80, port=5599, save=True, sweep=5.0, video=False, task=True):
    """-> dict of measurements."""
    compute = subprocess.Popen([sys.executable, "-m", "arglass.compute", "--port", str(port)], cwd=OUT.parent)
    world = World()
    rig = world.rig()
    stats = dict(pixel_error=[], angle_error=[], flat_error=[], depth_error=[], hand_error=[], hand_seen=0, round_trip=[], up_bytes=[],
                 down_bytes=[], compute=[], seen=0, expected=0, step_frames=[], done=False)
    path = hand_path(frames)
    writer, last_step = None, 0
    try:
        sock = connect(port)
        link.send(sock, dict(rig=rig.to_json(), task=TASK if task else None))
        if save:
            OUT.mkdir(exist_ok=True)
        for i in range(frames):
            world.look(sweep * np.sin(2 * np.pi * i / frames), 11.0)
            world.reach(path[i])
            images = {n: world.render(n) for n in ("stereo_l", "stereo_r", "rgb")}
            quality = [cv2.IMWRITE_JPEG_QUALITY, jpeg]
            blobs = {n: cv2.imencode(".jpg", cv2.cvtColor(images[n], cv2.COLOR_RGB2GRAY), quality)[1].tobytes() for n in ("stereo_l", "stereo_r")}
            blobs["rgb"] = cv2.imencode(".jpg", cv2.cvtColor(images["rgb"], cv2.COLOR_RGB2BGR), quality)[1].tobytes()
            sent = time.perf_counter()
            stats["up_bytes"].append(link.send(sock, dict(frame=i, sent=sent, debug=video), blobs))
            reply, extra, down = link.recv(sock)
            stats["round_trip"].append((time.perf_counter() - sent) * 1e3)
            stats["down_bytes"].append(down)
            stats["compute"].append(sum(reply["ms"].values()))
            state = reply.get("task") or {}
            if state.get("step", 0) > last_step:
                stats["step_frames"].append(i)
                last_step = state["step"]
            stats["done"] = bool(state.get("done"))

            deg_per_px = rig.views["eye_l"].fovy / rig.views["eye_l"].height
            for eye in ("eye_l", "eye_r"):
                truth = world.truth(eye)
                view = rig.views[eye]
                drawn = {b["label"]: b for b in reply["overlays"][eye]}
                for name, (pixel, _) in truth.items():
                    if not (0 <= pixel[0] < view.width and 0 <= pixel[1] < view.height):
                        continue  # really out of this eye's view
                    stats["expected"] += 1
                    if name in drawn:
                        stats["seen"] += 1
                        u0, v0, u1, v1 = drawn[name]["box"]
                        err = float(np.hypot((u0 + u1) / 2 - pixel[0], (v0 + v1) / 2 - pixel[1]))
                        stats["pixel_error"].append(err)
                        stats["angle_error"].append(err * deg_per_px)
                # Baseline for comparison: no depth, the detection is treated as infinitely far (direction only).
                for obj in reply["objects"]:
                    name, (u0, v0, u1, v1) = obj["label"], obj["box"]
                    if name not in truth:
                        continue
                    far = rig.views["rgb"].ray(np.array([[(u0 + u1) / 2, (v0 + v1) / 2]], float), 1000.0)
                    flat = view.project(view.from_left((far - rig.views["rgb"].t) @ rig.views["rgb"].R))[0]
                    if 0 <= truth[name][0][0] < view.width and 0 <= truth[name][0][1] < view.height:
                        stats["flat_error"].append(float(np.hypot(*(flat - truth[name][0]))) * deg_per_px)
            left_truth = world.truth("stereo_l")
            for obj in reply["objects"]:
                if obj["label"] == "hand":
                    stats["hand_seen"] += 1
                    stats["hand_error"].append(float(np.linalg.norm(np.array(obj["centre"]) - world.where("fingertip"))))
                else:
                    stats["depth_error"].append(abs(float(np.linalg.norm(obj["centre"])) - left_truth[obj["label"]][1]))

            if save and (video or i % max(frames // 8, 1) == 0):
                guide = reply.get("guide") or {"eye_l": [], "eye_r": []}
                eyes = np.hstack([eye_view(world, e, reply["overlays"][e], guide[e]) for e in ("eye_l", "eye_r")])
                rgb = cv2.cvtColor(images["rgb"], cv2.COLOR_RGB2BGR)
                for obj in reply["objects"]:
                    u0, v0, u1, v1 = obj["box"]
                    cv2.rectangle(rgb, (u0, v0), (u1, v1), BGR[obj["label"]], 2)
                panels = [cv2.cvtColor(cv2.cvtColor(cv2.resize(images[n], (480, 300)), cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2BGR) for n in ("stereo_l", "stereo_r")]
                depth = cv2.imdecode(np.frombuffer(extra["depth"], np.uint8), cv2.IMREAD_COLOR) if "depth" in extra else np.zeros((400, 640, 3), np.uint8)
                panels += [cv2.resize(depth, (480, 300)), cv2.copyMakeBorder(cv2.resize(rgb, (480, 270)), 0, 30, 0, 0, cv2.BORDER_CONSTANT)]
                for panel, text in zip(panels, ("STEREO LEFT (mono)", "STEREO RIGHT (mono)", "DEPTH computed (red = near)", "COLOUR CAMERA + detections")):
                    cv2.putText(panel, text, (10, 20), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(eyes, "LEFT EYE through the display", (12, 24), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(eyes, "RIGHT EYE through the display", (972, 24), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                status = np.zeros((34, 1920, 3), np.uint8)
                line = (f"frame {i}   up {stats['up_bytes'][-1] / 1024:.0f} kB   down {down / 1024:.1f} kB   round trip {stats['round_trip'][-1]:.0f} ms   "
                        f"task step {min(state.get('step', 0) + 1, len(TASK))}/{len(TASK)}{'  COMPLETE' if stats['done'] else ''}")
                cv2.putText(status, line, (12, 23), FONT, 0.6, (120, 230, 120), 1, cv2.LINE_AA)
                sheet = np.vstack([eyes, np.hstack(panels), status])
                if video:
                    if writer is None:
                        writer = cv2.VideoWriter(str(OUT / "loop.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (sheet.shape[1], sheet.shape[0]))
                    writer.write(sheet)
                if i % max(frames // 8, 1) == 0:
                    cv2.imwrite(str(OUT / f"frame_{i:03d}.png"), sheet)
        if writer is not None:
            writer.release()
        stats["frames"] = frames
        link.send(sock, dict(bye=True))
        sock.close()
    finally:
        try:  # never leave the compute process behind, whatever went wrong above
            compute.wait(timeout=3)
        except subprocess.TimeoutExpired:
            compute.kill()
    return stats


def report(stats, fps=30):
    mean = lambda key: float(np.mean(stats[key])) if stats[key] else float("nan")
    worst = lambda key: float(np.max(stats[key])) if stats[key] else float("nan")
    up = mean("up_bytes") * 8 * fps / 1e6
    print(f"objects drawn where an eye could see them: {stats['seen']} of {stats['expected']}")
    print(f"overlay position error: mean {mean('pixel_error'):.1f} px = {mean('angle_error'):.2f} deg, worst {worst('pixel_error'):.1f} px = {worst('angle_error'):.2f} deg")
    print(f"same overlays WITHOUT depth (direction only): mean {mean('flat_error'):.2f} deg, worst {worst('flat_error'):.2f} deg")
    print(f"object distance error: mean {mean('depth_error') * 1000:.0f} mm, worst {worst('depth_error') * 1000:.0f} mm")
    print(f"hand: found in {stats['hand_seen']} of {stats['frames']} frames; 3D fingertip error mean {mean('hand_error') * 1000:.0f} mm, worst {worst('hand_error') * 1000:.0f} mm")
    print(f"task: {'COMPLETE' if stats['done'] else 'NOT finished'}; steps ticked at frames {stats['step_frames']}")
    print(f"link up: {mean('up_bytes') / 1024:.0f} kB per frame -> {up:.1f} Mbit/s at {fps} fps; down: {mean('down_bytes') / 1024:.1f} kB per frame")
    print(f"round trip: mean {mean('round_trip'):.0f} ms (compute {mean('compute'):.0f} ms), worst {worst('round_trip'):.0f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--jpeg", type=int, default=80)
    parser.add_argument("--video", action="store_true", help="also write out/loop.mp4")
    args = parser.parse_args()
    report(run(args.frames, args.jpeg, video=args.video))
    print(f"pictures in {OUT}")
