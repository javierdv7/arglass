"""Spatial perception: where things are in 3D, from the stereo pair and the colour camera.

1. depth(): stereo matching on the two mono cameras gives a point for every pixel (left frame).
2. detect(): find objects in the colour image. Here: saturated colour blobs, a stand-in for a
   neural detector. Swapping in YOLOX or RT-DETR changes only this function.
3. locate(): the colour camera sees an object but not how far it is. Project the stereo point
   cloud into the colour image and take the points that land inside each detection.
"""
import cv2
import numpy as np

MAX_DISPARITY = 160  # pixels; with f = 384 px and a 120 mm baseline this reaches in to 0.29 m
_matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=MAX_DISPARITY, blockSize=5, P1=8 * 25, P2=32 * 25,
                                 uniquenessRatio=10, speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1)


def depth(left, right, rig):
    """Two rectified grey images -> HxWx3 points in the left frame (nan where matching failed)."""
    disparity = _matcher.compute(left, right).astype(np.float32) / 16.0
    view = rig.views["stereo_l"]
    f = view.K[0, 0]
    z = np.where(disparity > 1.0, f * rig.baseline / np.maximum(disparity, 1e-6), np.nan)
    u, v = np.meshgrid(np.arange(view.width), np.arange(view.height))
    x = (u - view.K[0, 2]) / f * z
    y = (v - view.K[1, 2]) / f * z
    return np.dstack([x, y, z])


def detect(colour, min_area=150):
    """BGR image -> list of (label, (u0, v0, u1, v1)). Labels are hue names; "hand" is the fingertip.

    Real hardware: objects from a neural detector, the hand from MediaPipe Hands (21 keypoints,
    Apache-2.0) run on both stereo images and triangulated. Everything downstream stays the same.
    """
    hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
    found = []
    for label, (lo, hi) in {"red": (0, 8), "yellow": (22, 34), "green": (45, 80), "blue": (100, 130), "hand": (140, 172)}.items():
        mask = cv2.inRange(hsv, (lo, 110, 60), (hi, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count > 1:  # one thing per colour: keep the largest blob
            x, y, w, h, area = max(stats[1:count], key=lambda row: row[4])
            if area >= (40 if label == "hand" else min_area):
                found.append((label, (int(x), int(y), int(x + w), int(y + h))))
    return found


def locate(detections, cloud, rig):
    """-> list of dict(label, box, centre (left frame, metres), size (w, h metres)). Detections with no depth are dropped."""
    points = cloud.reshape(-1, 3)
    points = points[np.isfinite(points[:, 2])]
    rgb = rig.views["rgb"]
    in_rgb = rgb.from_left(points)
    pixels = rgb.project(in_rgb)
    objects = []
    for label, (u0, v0, u1, v1) in detections:
        mu, mv = (u1 - u0) * 0.2, (v1 - v0) * 0.2  # use the middle of the box: its edges catch the background
        inside = (pixels[:, 0] > u0 + mu) & (pixels[:, 0] < u1 - mu) & (pixels[:, 1] > v0 + mv) & (pixels[:, 1] < v1 - mv)
        if inside.sum() < (6 if label == "hand" else 20):
            continue
        # distance of the visible surface from the colour camera; a fingertip is small, so take the nearest part of its box
        z = float(np.percentile(in_rgb[inside, 2], 25 if label == "hand" else 50))
        corners = rgb.ray(np.array([[u0, v0], [u1, v1], [(u0 + u1) / 2, (v0 + v1) / 2]], float), z)
        centre_left = (corners[2] - rgb.t) @ rgb.R  # back into the left frame
        objects.append(dict(label=label, box=[u0, v0, u1, v1], centre=centre_left.tolist(),
                            size=[float(corners[1, 0] - corners[0, 0]), float(corners[1, 1] - corners[0, 1])]))
    return objects
