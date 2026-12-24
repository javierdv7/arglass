"""Run: uv run pytest -s"""
import socket

import numpy as np

from arglass import link
from arglass.guidance import Task
from sim import run


def test_link_carries_metadata_and_blobs():
    a, b = socket.socketpair()
    blobs = {"x": b"\x00\x01" * 500, "y": b""}  # small: nobody reads the other end until send returns
    sent = link.send(a, dict(frame=7), blobs)
    meta, got, received = link.recv(b)
    assert meta == dict(frame=7) and got == blobs and sent == received


def test_a_step_needs_the_hand_to_stay_on_the_target():
    thing = lambda label, x: dict(label=label, centre=[x, 0, 0.5], size=[0.05, 0.05])
    task = Task([("red", "touch red")])
    task.update([thing("red", 0.0), thing("hand", 0.3)])  # far away
    task.update([thing("red", 0.0), thing("hand", 0.02)])  # one frame on it: passing by
    task.update([thing("red", 0.0), thing("hand", 0.3)])
    assert not task.done
    for _ in range(4):
        task.update([thing("red", 0.0), thing("hand", 0.02)])
    assert task.done


def test_guided_task_runs_end_to_end():
    stats = run.run(frames=90, save=False, port=5601)
    run.report(stats)
    assert stats["done"] and len(stats["step_frames"]) == 3  # the simulated hand finished all three steps
    assert stats["hand_seen"] == stats["frames"] and np.mean(stats["hand_error"]) < 0.03  # fingertip within 3 cm
    assert stats["seen"] >= 0.98 * stats["expected"] > 0
    assert np.mean(stats["angle_error"]) < 0.8  # degrees; the arm hides parts of objects, so looser than an empty table
    assert np.max(stats["depth_error"]) < 0.25  # metres
    # The point of the stereo cameras: with depth the overlay must beat the direction-only version clearly.
    assert np.mean(stats["angle_error"]) < 0.5 * np.mean(stats["flat_error"])


def test_real_hand_tracker_finds_hands_and_places_them_in_3d():
    import cv2
    from pathlib import Path
    from arglass import hands
    image = cv2.imread(str(Path(__file__).parent / "data" / "hands.jpg"))
    if image is None:  # the photo is not in the repo: any picture of one person showing both hands
        import pytest
        pytest.skip("put a photo at tests/data/hands.jpg")
    K = hands.intrinsics(image.shape[1], image.shape[0], 60)
    found = hands.Hands().find(image, K)
    assert len(found) == 2
    assert len(hands.People().find(image)) == 1  # the woman in the photo
    for hand in found:
        back = hand["xyz"] @ K.T
        error = np.abs(back[:, :2] / back[:, 2:] - hand["pixels"]).max()
        distance = np.linalg.norm(hand["xyz"][hands.INDEX_TIP])
        print(f"{hand['side']}: fingertip {distance * 100:.0f} cm from the camera, worst keypoint {error:.1f} px off")
        assert error < 0.03 * image.shape[1] and 0.15 < distance < 2.0


def test_gyro_correction_keeps_overlays_on_objects_while_the_head_turns():
    from sim import latency
    result = latency.measure(60, 0.100)
    print({k: round(v, 2) for k, v in result.items()})
    assert result["none"] > 4 and result["gyro"] < 1.5 and result["perfect"] < 0.5


def test_two_cameras_calibrate_from_the_scene_and_measure_depth():
    import cv2
    from sim.world import World
    from tools import p4_stereo
    world = World()
    world.look(0, 11.0)
    size, fov, baseline = (640, 400), 79.6, 0.12  # the simulated stereo pair: 55 deg vertical = 79.6 horizontal
    left, right = (cv2.cvtColor(world.render(n), cv2.COLOR_RGB2GRAY) for n in ("stereo_l", "stereo_r"))
    a, b = p4_stereo.match(left, right)
    calib = p4_stereo.solve(a, b, size, fov)
    assert calib["inliers"] > 50 and calib["t"][0] < -0.95  # the right camera is found on the right
    assert p4_stereo.solve(b, a, size, fov)["t"][0] > 0.95  # and swapped ports are noticed
    rect = p4_stereo.rectifier(calib, size, baseline)
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=7)
    z = p4_stereo.depth(left, right, rect, matcher)
    for name in ("red", "green", "blue"):
        point = world.where(name)
        u, v = p4_stereo.straighten(world.truth("stereo_l")[name][0][None], rect, 0)[0].astype(int)
        measured = float(np.nanmedian(z[v - 4:v + 5, u - 4:u + 5]))
        print(f"{name}: real {point[2]:.3f} m, measured {measured:.3f} m")
        assert abs(measured - point[2]) < 0.25 * point[2]  # scene-based calibration is rough: about 1 degree of pose error
    hand = lambda shift: dict(side="Left", pixels=np.column_stack([np.linspace(300, 340, 21) + shift, np.linspace(180, 220, 21)]))
    far = p4_stereo.hand_distances([hand(40)], [hand(0)], rect, 1.0)["Left"]
    assert abs(far - rect["K"][0, 0] * baseline / 40) < 0.25 * far
    assert p4_stereo.hand_distances([hand(0)], [hand(40)], rect, 1.0)["Left"] is None  # impossible shift: no number
