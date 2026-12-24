"""How far do overlays slide off their objects when the head turns, and does a gyro fix it?

    uv run python -m sim.latency            # table + out/latency.png

The cameras see the world at one moment; the boxes reach the displays `latency` later, and by then
the head has turned. Three cases, measured in the eye views:
  none      draw the boxes as computed (what sim.run does today)
  gyro      rotate the 3D positions by the head rotation a gyro measured during the delay
  perfect   also know how far the head moved sideways (needs full tracking: the limit, for scale)
The head turns about the neck, 10 cm behind the cameras, so a turn also shifts the cameras a little:
that part a gyro cannot see.
"""
from pathlib import Path

import cv2
import mujoco
import numpy as np

from arglass import display, perception
from sim.run import eye_view
from sim.world import HEAD, World

OUT = Path(__file__).resolve().parents[1] / "out"
NECK = np.array([-0.10, 0.0, -0.08])  # pivot relative to the head origin, metres
PITCH = 11.0


def turn(world, yaw):
    """Head yaw in degrees about the neck pivot."""
    world.look(yaw, PITCH)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    world.data.mocap_pos[0] = np.array(HEAD) + NECK - np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ NECK
    mujoco.mj_forward(world.model, world.data)


def see(world, rig):
    """One frame of perception at the current head pose -> objects in the left camera frame."""
    grey = lambda name: cv2.cvtColor(world.render(name), cv2.COLOR_RGB2GRAY)
    cloud = perception.depth(grey("stereo_l"), grey("stereo_r"), rig)
    found = perception.detect(cv2.cvtColor(world.render("rgb"), cv2.COLOR_RGB2BGR))
    return [o for o in perception.locate(found, cloud, rig) if o["label"] != "hand"]


def moved(objects, R, t):
    return [dict(o, centre=(R @ np.array(o["centre"]) + t).tolist()) for o in objects]


def error(world, rig, boxes):
    """Mean angle between each drawn box centre and the real object, over both eyes. Degrees."""
    errors = []
    for eye in ("eye_l", "eye_r"):
        view, truth = rig.views[eye], world.truth(eye)
        for box in boxes[eye]:
            pixel = truth[box["label"]][0]
            if 0 <= pixel[0] < view.width and 0 <= pixel[1] < view.height:
                u0, v0, u1, v1 = box["box"]
                errors.append(np.hypot((u0 + u1) / 2 - pixel[0], (v0 + v1) / 2 - pixel[1]) * view.fovy / view.height)
    return float(np.mean(errors)) if errors else float("nan")


def measure(speed, latency, world=None, picture=False):
    """speed deg/s, latency s -> {case: mean error in degrees} (and the eye pictures if asked)."""
    world = world or World()
    rig = world.rig()
    start = -speed * latency / 2  # centre the turn so the objects stay in view
    turn(world, start)
    objects = see(world, rig)
    R0, t0 = world.pose("stereo_l")
    turn(world, start + speed * latency)  # the moment the picture reaches the eye
    R1, t1 = world.pose("stereo_l")
    spin = R1 @ R0.T  # what a gyro integrates over the delay
    cases = {"none": objects, "gyro": moved(objects, spin, np.zeros(3)), "perfect": moved(objects, spin, t1 - spin @ t0)}
    boxes = {name: display.overlays(objs, rig) for name, objs in cases.items()}
    result = {name: error(world, rig, b) for name, b in boxes.items()}
    if picture:
        result["pictures"] = {name: eye_view(world, "eye_l", b["eye_l"], []) for name, b in boxes.items()}
    return result


if __name__ == "__main__":
    world = World()
    print("mean overlay error in degrees (an object 5 cm wide at 70 cm spans 4 degrees)")
    print(f"{'head turn':>10} {'delay':>7} {'none':>7} {'gyro':>7} {'perfect':>8}")
    for latency in (0.045, 0.100):
        for speed in (0, 30, 60, 120):
            r = measure(speed, latency, world)
            print(f"{speed:>6} d/s {latency * 1e3:>5.0f}ms {r['none']:>7.2f} {r['gyro']:>7.2f} {r['perfect']:>8.2f}")
    shots = measure(60, 0.100, world, picture=True)["pictures"]
    for name, text in (("none", "NO CORRECTION"), ("gyro", "GYRO CORRECTION"), ("perfect", "PERFECT TRACKING")):
        cv2.putText(shots[name], f"{text}: head turning 60 deg/s, 100 ms delay, left eye", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    OUT.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT / "latency.png"), np.vstack([shots[n] for n in ("none", "gyro", "perfect")]))
    print(OUT / "latency.png")
