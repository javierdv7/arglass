"""Two ESP32-P4 cameras as a pair of eyes: left view, right view and the depth between them.

    uv run python -m tools.p4_stereo PORT_A:180 PORT_B:180 --baseline 0.065              # http://localhost:8080
    uv run python -m tools.p4_stereo PORT_A:180 PORT_B:180 --baseline 0.065 --calibrate  # after moving a camera

":180" turns that camera's picture upright (0, 90, 180, 270 clockwise). Which port is the left eye is worked out
by the calibration. Four panels:
  LEFT EYE, RIGHT EYE   each camera, full sensor, with the hands and people found in ITS OWN picture. Drawn per
                        eye, the overlay sits at the object's depth when the two are shown one to each eye.
  DEPTH                 the left picture with distance painted over it: red = near (0.25 m), blue = far (4 m).
  FROM ABOVE            the same points seen from the ceiling, with range rings, and people and hands marked.
People and hands get a distance in metres; a hand seen by both cameras is triangulated directly.

Calibration (calib/p4_stereo.json) is made from the scene itself: matching points in a few picture pairs give how
the second camera is turned and where it sits relative to the first. Keep the scene still and detailed while it runs.

shortcut: the lens angle is estimated from the same points (weakly) or given with --fov, lens distortion is
ignored, and the scale comes from the --baseline you measure. The boards are not synchronised, so moving things
get wrong depth. For numbers to trust: chessboard calibration (cv2.stereoCalibrate) on a rigid bar.
"""
import argparse
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from arglass import hands
from tools import p4_stream

CALIB = Path(__file__).resolve().parents[1] / "calib" / "p4_stereo.json"
ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
SIZE = (640, 480)  # stereo work is done at this size: fast enough, and the pictures are soft anyway
NEAR, FAR = 0.25, 4.0
GOOD = 60  # scene points that must agree before a calibration is accepted
FLAT = np.zeros(5)  # lens distortion: none assumed
FONT = cv2.FONT_HERSHEY_SIMPLEX
newest = {}  # camera index 0/1 -> (latest upright, colour-corrected picture, time it arrived)


def camera(index, port, rotate, baud):
    try:
        for jpeg in p4_stream.frames(port, baud):
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                newest[index] = (hands.white_balance(cv2.rotate(image, ROTATE[rotate]) if rotate else image), time.time())
    except Exception as problem:
        print(f"camera {index} ({port}) stopped: {problem}", flush=True)
        os._exit(1)


def grey(image):
    return cv2.cvtColor(cv2.resize(image, SIZE), cv2.COLOR_BGR2GRAY)


def match(first, second):
    """Two grey pictures -> (Nx2, Nx2) pixel positions of the same scene points."""
    sift = cv2.SIFT_create(3000)
    ka, da = sift.detectAndCompute(first, None)
    kb, db = sift.detectAndCompute(second, None)
    if da is None or db is None or len(kb) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    return np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 2), np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 2)


def solve(a, b, size, fov):
    """Matching points -> dict(fov, R, t unit vector, inliers, keep): the second camera's pose seen from the first. None if it fails."""
    if len(a) < 20:
        return None
    K = hands.intrinsics(size[0], size[1], fov)
    try:
        E, mask = cv2.findEssentialMat(a, b, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        if E is None or E.shape != (3, 3):
            return None
        count, R, t, mask = cv2.recoverPose(E, a, b, K, mask=mask)
    except cv2.error:  # degenerate point set
        return None
    return dict(fov=fov, R=R.tolist(), t=t.ravel().tolist(), inliers=int(count), keep=mask.ravel() > 0)


def rectifier(calib, size, baseline):
    """Everything needed to turn the two pictures into a row-aligned pair with metric depth."""
    K = hands.intrinsics(size[0], size[1], calib["fov"])
    R1, R2, P1, P2, *_ = cv2.stereoRectify(K, FLAT, K, FLAT, size, np.array(calib["R"]), np.array(calib["t"]).reshape(3, 1) * baseline, alpha=1)
    maps = [cv2.initUndistortRectifyMap(K, FLAT, R, P, size, cv2.CV_16SC2) for R, P in ((R1, P1), (R2, P2))]
    full = np.full(size[::-1], 255, np.uint8)  # where each straightened picture really has picture, shrunk a little
    seen = [cv2.erode(cv2.remap(full, *m, cv2.INTER_NEAREST), np.ones((9, 9), np.uint8)) > 0 for m in maps]
    return dict(K=K, R=(R1, R2), P=(P1, P2), maps=maps, seen=seen, f=float(P1[0, 0]), baseline=baseline)


def straighten(points, rect, which):
    """Nx2 pixels in camera `which` (0 left, 1 right) -> pixels in its row-aligned picture."""
    return cv2.undistortPoints(np.float32(points).reshape(-1, 1, 2), rect["K"], FLAT, R=rect["R"][which], P=rect["P"][which]).reshape(-1, 2)


def depth(left, right, rect, matcher):
    """Grey pictures at SIZE -> metres for every pixel of the row-aligned left picture (nan = unknown)."""
    a = cv2.remap(left, *rect["maps"][0], cv2.INTER_LINEAR)
    b = cv2.remap(right, *rect["maps"][1], cv2.INTER_LINEAR)
    shift = matcher.compute(a, b).astype(np.float32) / 16
    u = np.clip((np.arange(shift.shape[1])[None] - shift).astype(int), 0, shift.shape[1] - 1)
    real = rect["seen"][0] & np.take_along_axis(rect["seen"][1], u, 1)  # both ends of the match lie on real picture, not on the black border
    z = np.where((shift > 0.5) & real, rect["f"] * rect["baseline"] / np.maximum(shift, 0.5), np.nan)
    return np.where(z <= 2 * FAR, z, np.nan)


def paint(z):
    nearness = (1 / np.nan_to_num(z, nan=1e9) - 1 / FAR) / (1 / NEAR - 1 / FAR)
    picture = cv2.applyColorMap(np.clip(nearness * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    picture[~np.isfinite(z)] = 0
    return picture


def hand_distances(found_l, found_r, rect, scale):
    """Pair hands by side label -> {side: metres or None}, from the sideways shift of the 21 keypoints after row alignment."""
    out = {}
    for a in found_l:
        for b in found_r:
            if a["side"] == b["side"]:
                shift = float(np.mean(straighten(a["pixels"] * scale, rect, 0)[:, 0] - straighten(b["pixels"] * scale, rect, 1)[:, 0]))
                out[a["side"]] = rect["f"] * rect["baseline"] / shift if shift > 1 else None
    return out


def calibration(a, b, fov=0):
    """Matching points (camera 0, camera 1) -> calib dict, or None. Works out which camera is the left one."""
    tries = [t for t in (solve(a, b, SIZE, angle) for angle in ([fov] if fov else range(50, 141, 10))) if t]
    if not tries:
        return None
    for t in tries:
        print(f"  lens angle {t['fov']:>3} deg: {t['inliers']} points agree", flush=True)
    best, order = max(tries, key=lambda t: t["inliers"]), [0, 1]
    if best["t"][0] > 0:  # the second camera sits to the LEFT of the first: the ports are the other way round
        order, (a, b) = [1, 0], (b, a)
        best = solve(a, b, SIZE, best["fov"])
    keep = best.pop("keep")
    rect = rectifier(best, SIZE, 1.0)
    rows = np.abs(straighten(a[keep], rect, 0)[:, 1] - straighten(b[keep], rect, 1)[:, 1])
    return dict(best, order=order, points=len(a), row_error_px=float(np.median(rows)))


def calibrate(fov, pairs=8):
    """Collect matches from a few picture pairs of a still scene and solve. -> calib dict or None."""
    a, b = np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    for _ in range(pairs):
        more = match(grey(newest[0][0]), grey(newest[1][0]))
        a, b = np.vstack([a, more[0]]), np.vstack([b, more[1]])
        time.sleep(0.4)
    a, keep = np.unique(a.round(), axis=0, return_index=True)  # a still scene repeats its points: repeats break the solver
    b = b[keep]
    print(f"calibration: {len(a)} matching points from {pairs} picture pairs", flush=True)
    return calibration(a, b, fov)


def keep_calibrating(fov, state):
    """Background: try until enough scene points agree, then save and hand the result to the display loop."""
    while True:
        calib = calibrate(fov) if len(newest) == 2 else None
        state["note"] = f"{calib['inliers'] if calib else 0} matching points, need {GOOD}"
        if calib and calib["inliers"] >= GOOD:
            CALIB.parent.mkdir(exist_ok=True)
            CALIB.write_text(json.dumps(calib, indent=1))
            state["calib"] = calib
            return


def distance_at(z, rect, point):
    """Metres at a pixel of the left picture (SIZE scale), or None where depth is unknown."""
    u, v = straighten(np.array([point]), rect, 0)[0].astype(int)
    patch = z[max(v - 10, 0):v + 11, max(u - 10, 0):u + 11]
    return (float(np.nanmedian(patch)), u) if patch.size and np.isfinite(patch).mean() > 0.3 else None


def see_through(left, z):
    """The left picture with depth painted over it, and a legend: shapes stay recognisable, colour says how far."""
    picture = cv2.cvtColor(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    known = np.isfinite(z)
    picture[known] = (0.4 * picture[known] + 0.6 * paint(z)[known]).astype(np.uint8)
    height = picture.shape[0]
    for k, metres in enumerate((0.3, 0.5, 1, 2, 4)):
        colour = paint(np.array([[metres]], np.float32))[0, 0].tolist()
        cv2.rectangle(picture, (10 + k * 66, height - 28), (10 + k * 66 + 60, height - 8), colour, -1)
        cv2.putText(picture, f"{metres} m", (16 + k * 66, height - 13), FONT, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(picture, f"DEPTH over the left picture   {known.mean() * 100:.0f}% known", (8, 22), FONT, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return picture


def radar(z, rect, things):
    """The scene from above: you at the bottom, range rings in metres, every depth point, and what was recognised."""
    width, height = SIZE
    canvas = np.zeros((height, width, 3), np.uint8)
    scale, origin = (height - 50) / FAR, (width // 2, height - 22)
    f, cx = rect["f"], rect["P"][0][0, 2]
    place = lambda x, metres: (int(origin[0] + x * scale), int(origin[1] - metres * scale))
    for metres in (1, 2, 3, 4):
        cv2.ellipse(canvas, origin, (int(metres * scale), int(metres * scale)), 0, 180, 360, (70, 70, 70), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{metres} m", (origin[0] + 4, origin[1] - int(metres * scale) + 14), FONT, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
    for edge in (0, width):  # what the cameras can see
        cv2.line(canvas, origin, place((edge - cx) / f * FAR, FAR), (70, 70, 70), 1, cv2.LINE_AA)
    v, u = np.nonzero(np.isfinite(z[::2, ::2]))
    v, u = v * 2, u * 2
    metres = z[v, u]
    px, py = (origin[0] + (u - cx) / f * metres * scale).astype(int), (origin[1] - metres * scale).astype(int)
    ok = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    canvas[py[ok], px[ok]] = paint(metres[ok][None])[0]
    for label, colour, x, metres in things:
        cv2.circle(canvas, place(x, metres), 9, colour, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{label} {metres:.1f} m", (place(x, metres)[0] + 13, place(x, metres)[1] + 5), FONT, 0.55, colour, 2, cv2.LINE_AA)
    cv2.drawMarker(canvas, origin, (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 16, 2)
    cv2.putText(canvas, "YOU", (origin[0] + 14, origin[1] + 6), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "FROM ABOVE   left <-> right, forward is up", (8, 22), FONT, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def waiting(note):
    panel = np.zeros((SIZE[1], 2 * SIZE[0], 3), np.uint8)
    for k, text in enumerate(("CALIBRATING 3D", "point both cameras at the same still scene with detail", "(desk with objects, shelf, poster: not ceiling or bare wall)", note)):
        cv2.putText(panel, text, (40, 170 + 50 * k), FONT, 1.1 if k == 0 else 0.8, (0, 220, 255) if k in (0, 3) else (220, 220, 220), 2, cv2.LINE_AA)
    return panel


def run(ports, baud, fov, baseline, http, recalibrate):
    for index, spec in enumerate(ports):
        port, _, rotate = spec.rpartition(":") if spec.rsplit(":", 1)[-1].isdigit() else (spec, "", "0")
        threading.Thread(target=camera, args=(index, port, int(rotate), baud), daemon=True).start()
        time.sleep(1.5)  # start the boards one after the other: both drawing start-up current at once may be what stalls one
    server = ThreadingHTTPServer(("127.0.0.1", http), p4_stream.Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"http://localhost:{http}", flush=True)
    state = dict(calib=None if recalibrate or not CALIB.exists() else json.loads(CALIB.read_text()), note="waiting for both cameras")
    if not state["calib"]:
        threading.Thread(target=keep_calibrating, args=(fov, state), daemon=True).start()
    tracker, crowd, rect, clock = hands.Hands(), hands.People(), None, time.time()
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=7, P1=8 * 49, P2=32 * 49, uniquenessRatio=12, speckleWindowSize=120, speckleRange=2, disp12MaxDiff=1)
    blank = (np.zeros((960, 1280, 3), np.uint8), 0.0)
    while True:
        if not newest:
            time.sleep(0.05)
            continue
        calib = state["calib"]
        if calib and not rect:
            rect = rectifier(calib, SIZE, baseline)
            print(f"left eye = {ports[calib['order'][0]]}; lens angle {calib['fov']} deg; {calib['inliers']} of {calib['points']} points agree; "
                  f"rows differ by {calib['row_error_px']:.1f} px after alignment (under 1 is good)", flush=True)
        order = calib["order"] if calib else [0, 1]
        shot = {side: newest.get(order[k], blank) for k, side in enumerate("LR")}
        image = {side: shot[side][0].copy() for side in "LR"}
        lost = [side for side in "LR" if time.time() - shot[side][1] > 1.5]
        small = SIZE[0] / image["L"].shape[1]
        found = {side: tracker.find(image[side]) for side in "LR"}
        people = {side: crowd.find(image[side]) for side in "LR"}
        if rect and not lost:
            z = depth(grey(image["L"]), grey(image["R"]), rect, matcher)
            things = []  # (label, colour, metres to the side, metres ahead) for the view from above
            for u0, v0, u1, v1, _ in people["L"]:
                at = distance_at(z, rect, ((u0 + u1) / 2 * small, (v0 + v1) / 2 * small))
                if at:
                    things.append(("person", (0, 200, 255), (at[1] - rect["P"][0][0, 2]) / rect["f"] * at[0], at[0]))
                    cv2.putText(image["L"], f"{at[0]:.1f} m", (u0 + 6, v0 + 40), FONT, 1.2, (0, 200, 255), 3, cv2.LINE_AA)
            by_stereo = hand_distances(found["L"], found["R"], rect, small)
            for hand in found["L"]:
                at = distance_at(z, rect, np.array(hand["fingertip"]) * small)
                metres = by_stereo.get(hand["side"]) or (at[0] if at else None)  # both eyes on the hand beats the depth map
                if metres:
                    u = straighten(np.array([hand["fingertip"]]) * small, rect, 0)[0, 0]
                    things.append(("hand", (255, 0, 255), (u - rect["P"][0][0, 2]) / rect["f"] * metres, metres))
                    for side in "LR":
                        for other in found[side]:
                            if other["side"] == hand["side"]:
                                tip = (int(other["fingertip"][0]) + 14, int(other["fingertip"][1]) + 34)
                                cv2.putText(image[side], f"{metres * 100:.0f} cm", tip, FONT, 1.1, (255, 255, 0), 3, cv2.LINE_AA)
            straight_left = cv2.remap(cv2.resize(image["L"], SIZE), *rect["maps"][0], cv2.INTER_LINEAR)
            bottom = np.hstack([see_through(straight_left, z), radar(z, rect, things)])
        else:
            bottom = waiting("a camera has no signal" if rect else state["note"])
        panels = []
        for side in "LR":
            hands.draw(hands.draw_people(image[side], people[side]), found[side])
            cv2.putText(image[side], f"{'LEFT' if side == 'L' else 'RIGHT'} EYE  hands {len(found[side])}  people {len(people[side])}", (14, 40), FONT, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
            if side in lost:  # say so: an old picture looks like a working camera
                cv2.putText(image[side], "NO SIGNAL", (300, 500), FONT, 4, (0, 0, 255), 8, cv2.LINE_AA)
            panels.append(cv2.resize(image[side], SIZE))
        rate, clock = 1 / max(time.time() - clock, 1e-3), time.time()
        cv2.putText(panels[1], f"{rate:.0f} fps", (SIZE[0] - 70, 20), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        jpeg = cv2.imencode(".jpg", np.vstack([np.hstack(panels), bottom]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with p4_stream.fresh:
            p4_stream.latest = jpeg
            p4_stream.fresh.notify_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ports", nargs=2, help="serial ports of the two cameras, each optionally :rotation")
    parser.add_argument("--baud", type=int, default=4_000_000)
    parser.add_argument("--fov", type=float, default=0, help="lens horizontal field of view in degrees; 0 = estimate during calibration")
    parser.add_argument("--baseline", type=float, default=0.065, help="distance between the two lenses in metres: measure it, every distance scales with it")
    parser.add_argument("--calibrate", action="store_true", help="redo the calibration (after a camera moved)")
    parser.add_argument("--http", type=int, default=8080)
    args = parser.parse_args()
    run(args.ports, args.baud, args.fov, args.baseline, args.http, args.calibrate)
