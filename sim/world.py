"""Simulated glasses in a simulated room (MuJoCo).

The head carries what the real glasses will carry: two mono cameras at the corners, one colour
camera on the nose bridge, and two "eye" cameras that stand in for the wearer's eyes looking
through the displays. The eye cameras exist only to check the result: the real product has no
camera there, which is exactly why this has to be tested in simulation first.
"""
import mujoco
import numpy as np

from arglass.rig import Rig, View

# name: (position in the head frame [x forward, y left, z up] metres, width, height, vertical fov)
CAMERAS = {
    "stereo_l": ((0.000, 0.060, 0.000), 640, 400, 55.0),  # OV9281-class, 120 mm apart
    "stereo_r": ((0.000, -0.060, 0.000), 640, 400, 55.0),
    "rgb": ((0.005, 0.000, -0.012), 960, 540, 60.0),
    "eye_l": ((-0.022, 0.0315, -0.022), 960, 540, 20.2),  # 63 mm between pupils, 40 degree diagonal birdbath
    "eye_r": ((-0.022, -0.0315, -0.022), 960, 540, 20.2),
}
# name: (shape, size, position, rgb). The colours are what the stand-in detector looks for.
OBJECTS = {
    "red": ("box", "0.04 0.04 0.06", (0.55, 0.12, 0.81), "0.85 0.08 0.08"),
    "green": ("sphere", "0.045", (0.70, -0.10, 0.795), "0.10 0.70 0.15"),
    "blue": ("cylinder", "0.035 0.07", (0.95, 0.05, 0.82), "0.10 0.20 0.85"),
    "yellow": ("box", "0.05 0.05 0.05", (1.30, -0.22, 0.80), "0.90 0.80 0.05"),
}
HEAD = (0.0, 0.0, 1.05)
HAND_REST = (0.35, -0.18, 0.80)  # fingertip, world
TO_CV = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera (x right, y up, looks along -z) -> OpenCV (y down, z forward)


def xml():
    cams = "".join(f'<camera name="{n}" pos="{p[0]} {p[1]} {p[2]}" xyaxes="0 -1 0 0 0 1" fovy="{fov}"/>' for n, (p, _, _, fov) in CAMERAS.items())
    objs = "".join(f'<body name="{n}" pos="{p[0]} {p[1]} {p[2]}"><geom name="{n}" type="{shape}" size="{size}" material="{n}"/></body>'
                   for n, (shape, size, p, _) in OBJECTS.items())
    # Speckled textures: stereo matching cannot work on a perfectly plain surface, in simulation or in real life.
    mats = "".join(f'<texture name="{n}" type="cube" builtin="flat" mark="random" random="0.08" rgb1="{rgb}" markrgb="1 1 1" width="128" height="128"/>'
                   f'<material name="{n}" texture="{n}" specular="0.1"/>' for n, (_, _, _, rgb) in OBJECTS.items())
    return f"""<mujoco model="arglass_room">
<visual><global offwidth="960" offheight="540"/><headlight ambient=".5 .5 .5" diffuse=".6 .6 .6" specular="0 0 0"/><quality shadowsize="2048"/></visual>
<asset>
  <texture name="floor" type="2d" builtin="checker" rgb1=".55 .55 .55" rgb2=".42 .42 .42" width="256" height="256"/>
  <material name="floor" texture="floor" texrepeat="8 8"/>
  <texture name="table" type="cube" builtin="flat" mark="random" random="0.15" rgb1=".62 .58 .52" markrgb=".35 .32 .28" width="256" height="256"/>
  <material name="table" texture="table"/>
  <texture name="wall" type="2d" builtin="checker" rgb1=".70 .70 .72" rgb2=".60 .60 .63" width="256" height="256"/>
  <material name="wall" texture="wall" texrepeat="6 4"/>
  {mats}
</asset>
<worldbody>
  <light pos="0.5 0 2.5" dir="0.2 0 -1" diffuse=".7 .7 .7"/>
  <geom type="plane" size="4 4 .1" material="floor"/>
  <geom type="box" pos="2.6 0 1.2" size=".05 2.5 1.2" material="wall"/>
  <geom type="box" pos="0.95 0 0.375" size="0.6 0.5 0.375" material="table"/>
  {objs}
  <body name="head" mocap="true" pos="{HEAD[0]} {HEAD[1]} {HEAD[2]}">{cams}</body>
  <body name="hand" mocap="true" pos="{HAND_REST[0]} {HAND_REST[1]} {HAND_REST[2]}">
    <geom name="fingertip" type="sphere" size="0.015" rgba="0.95 0.10 0.75 1"/>  <!-- the stand-in tracker looks for this colour -->
    <!-- finger, palm and sleeve lie flat and low behind the tip, so the head cameras see the tip over them -->
    <geom type="capsule" fromto="-0.014 -0.003 -0.002 -0.085 -0.02 -0.012" size="0.008" rgba=".85 .66 .56 1"/>
    <geom type="box" pos="-0.13 -0.035 -0.022" size="0.042 0.036 0.011" euler="0 6 14" rgba=".85 .66 .56 1"/>
    <geom type="capsule" fromto="-0.17 -0.05 -0.03 -0.42 -0.15 -0.08" size="0.022" rgba=".32 .32 .34 1"/>  <!-- grey sleeve: a coloured one would be taken for an object -->
  </body>
</worldbody>
</mujoco>"""


class World:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(xml())
        self.data = mujoco.MjData(self.model)
        self._renderers = {}
        self.look(0, 0)

    def look(self, yaw, pitch):
        """Turn the head (degrees). Positive yaw looks left, positive pitch looks down."""
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.radians([0.0, pitch, yaw]), "xyz")
        self.data.mocap_quat[0] = quat
        mujoco.mj_forward(self.model, self.data)

    def reach(self, point):
        """Put the fingertip at a world point."""
        self.data.mocap_pos[1] = point
        mujoco.mj_forward(self.model, self.data)

    def where(self, geom):
        """A geom's centre in the left stereo camera frame: what perfect tracking would report."""
        R, t = self.pose("stereo_l")
        return R @ self.data.geom(geom).xpos + t

    def render(self, camera):
        """-> HxWx3 uint8 RGB."""
        _, width, height, _ = CAMERAS[camera]
        if (width, height) not in self._renderers:
            self._renderers[(width, height)] = mujoco.Renderer(self.model, height, width)
        renderer = self._renderers[(width, height)]
        renderer.update_scene(self.data, camera)
        return renderer.render()

    def pose(self, camera):
        """World -> camera, OpenCV convention: X_cam = R @ X_world + t."""
        cam = self.data.cam(camera)
        R = TO_CV @ cam.xmat.reshape(3, 3).T
        return R, -R @ cam.xpos

    def rig(self):
        """Factory calibration: every view relative to the left stereo camera."""
        R0, t0 = self.pose("stereo_l")
        views = {}
        for name, (_, width, height, fov) in CAMERAS.items():
            R, t = self.pose(name)
            views[name] = View(width, height, fov, R @ R0.T, t - R @ R0.T @ t0)
        return Rig(views)

    def truth(self, camera):
        """Where each object really is: {name: (pixel in that camera, distance from it in metres)}."""
        R, t = self.pose(camera)
        _, width, height, fov = CAMERAS[camera]
        view = View(width, height, fov, np.eye(3), np.zeros(3))
        out = {}
        for name in OBJECTS:
            p = R @ self.data.geom(name).xpos + t
            out[name] = (view.project(p[None])[0], float(np.linalg.norm(p)))
        return out
