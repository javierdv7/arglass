"""The rig: every camera and both eye displays, as pinhole models in one shared frame.

Frame convention (OpenCV): x right, y down, z forward. The LEFT stereo camera is the origin.
`pose` of a view is (R, t) such that  X_view = R @ X_left + t.

On real hardware these numbers come from calibration (stereo calibration for the cameras,
SPAAM for the eye displays). In the simulator they are read straight from the model, which is
what lets us measure how much error a bad calibration would cause.
"""
import json
from dataclasses import dataclass

import numpy as np


@dataclass
class View:
    width: int
    height: int
    fovy: float  # vertical field of view, degrees
    R: np.ndarray
    t: np.ndarray

    @property
    def K(self):
        f = (self.height / 2) / np.tan(np.radians(self.fovy) / 2)
        return np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1.0]])

    def from_left(self, points):
        """Nx3 points in the left-camera frame -> this view's frame."""
        return points @ self.R.T + self.t

    def project(self, points):
        """Nx3 points in this view's frame -> Nx2 pixels. Points behind the view give nan."""
        z = np.where(points[:, 2:3] > 1e-6, points[:, 2:3], np.nan)
        uv = (points / z) @ self.K.T
        return uv[:, :2]

    def ray(self, pixels, depth):
        """Nx2 pixels at a given z depth -> Nx3 points in this view's frame."""
        homog = np.column_stack([pixels, np.ones(len(pixels))])
        return (homog @ np.linalg.inv(self.K).T) * depth


@dataclass
class Rig:
    views: dict  # name -> View; names: stereo_l, stereo_r, rgb, eye_l, eye_r

    @property
    def baseline(self):
        return float(np.linalg.norm(self.views["stereo_r"].t))

    def to_json(self):
        return json.dumps({n: dict(width=v.width, height=v.height, fovy=v.fovy, R=v.R.tolist(), t=v.t.tolist())
                           for n, v in self.views.items()})

    @staticmethod
    def from_json(text):
        return Rig({n: View(d["width"], d["height"], d["fovy"], np.array(d["R"]), np.array(d["t"]))
                    for n, d in json.loads(text).items()})
