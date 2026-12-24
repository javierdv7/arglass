"""Real hand tracking: MediaPipe Hands (Apache-2.0), 21 keypoints per hand.

This is what replaces the magenta-ball stand-in in perception.detect() on real hardware.
One camera is enough for a rough 3D position: MediaPipe also returns the keypoints in metres
relative to the hand itself, and fitting those to the pixels (PnP) gives where the hand is in
front of the camera. Stereo stays the accurate source of depth; this works before it exists.
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
INDEX_TIP = 8
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def intrinsics(width, height, fov_x_deg):
    """Pinhole camera matrix from the horizontal field of view. shortcut: a guess until the lens is
    calibrated with a chessboard; 3D positions scale with this error."""
    f = width / 2 / np.tan(np.radians(fov_x_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


class Hands:
    def __init__(self, max_hands=2):
        self._model = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), num_hands=max_hands))

    def find(self, bgr, K=None):
        """-> list of dict(side, pixels 21x2, fingertip (u, v), and with K: xyz 21x3 metres in the camera frame)."""
        height, width = bgr.shape[:2]
        result = self._model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        hands = []
        for points, world, side in zip(result.hand_landmarks, result.hand_world_landmarks, result.handedness):
            pixels = np.array([[p.x * width, p.y * height] for p in points])
            hand = dict(side=side[0].category_name, pixels=pixels, fingertip=tuple(pixels[INDEX_TIP]))
            if K is not None:
                model = np.array([[p.x, p.y, p.z] for p in world])  # metres, origin near the hand centre
                ok, rvec, tvec = cv2.solvePnP(model, pixels, K, None, flags=cv2.SOLVEPNP_SQPNP)
                if ok:
                    hand["xyz"] = model @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()
            hands.append(hand)
        return hands


def draw(bgr, hands):
    for hand in hands:
        pixels = hand["pixels"].astype(int)
        for a, b in BONES:
            cv2.line(bgr, tuple(pixels[a]), tuple(pixels[b]), (0, 255, 0), 2, cv2.LINE_AA)
        tip = tuple(pixels[INDEX_TIP])
        cv2.circle(bgr, tip, 8, (255, 0, 255), 2, cv2.LINE_AA)
        label = hand["side"] + (f" {np.linalg.norm(hand['xyz'][INDEX_TIP]) * 100:.0f} cm" if "xyz" in hand else "")
        cv2.putText(bgr, label, (tip[0] + 12, tip[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2, cv2.LINE_AA)
    return bgr


def white_balance(bgr):
    """Grey-world: scale each channel to the same mean. Removes the green cast of the uncalibrated sensor."""
    means = bgr.reshape(-1, 3).mean(0)
    return np.clip(bgr * (means.mean() / np.maximum(means, 1)), 0, 255).astype(np.uint8)


class People:
    """People around the wearer: EfficientDet-Lite0 (Apache-2.0), boxes only, nobody is identified."""

    def __init__(self, min_score=0.4):
        self._model = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL.with_name("efficientdet_lite0.tflite"))),
            category_allowlist=["person"], score_threshold=min_score))

    def find(self, bgr):
        """-> list of (u0, v0, u1, v1, score)."""
        result = self._model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        return [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.origin_x + d.bounding_box.width,
                 d.bounding_box.origin_y + d.bounding_box.height, d.categories[0].score) for d in result.detections]


def draw_people(bgr, people):
    for u0, v0, u1, v1, score in people:
        cv2.rectangle(bgr, (u0, v0), (u1, v1), (0, 200, 255), 2)
        cv2.putText(bgr, f"person {score * 100:.0f}%", (u0 + 4, max(v0 - 8, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
    return bgr
