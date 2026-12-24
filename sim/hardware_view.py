"""See the hardware: every part of the minimum build as a block at its real size, where it goes.

    uv run python -m sim.hardware_view                              # pictures in out/hardware_*.png
    uv run python -m mujoco.viewer --mjcf out/hardware.xml          # turn it round with the mouse

LAYOUT STUDY, not CAD. Sizes come from datasheets where one exists; the rest are marked "est."
and must be measured on the real parts before any bracket is drawn.
Frame: x forward, y to the wearer's left, z up, origin midway between the eyes. Millimetres.
"""
from pathlib import Path

import cv2
import mujoco
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "out"
IPD = 63.0
# name: (centre, full size, colour, note)
PARTS = {
    "optics L": ((24, IPD / 2, -2), (20, 30, 22), (0.25, 0.70, 0.95), "birdbath + 0.49 in micro-OLED, est. 30 x 22 x 20"),
    "optics R": ((24, -IPD / 2, -2), (20, 30, 22), (0.25, 0.70, 0.95), ""),
    "stereo camera": ((30, 0, 21), (14.8, 120, 20), (0.95, 0.35, 0.25), "dual OV9281 bar, est. 120 x 20 x 14.8"),
    "colour camera": ((33, 0, 7), (6, 60, 8.5), (0.98, 0.80, 0.20), "OV5693 strip 60 x 8.5"),
    "display driver": ((-55, -74, 4), (83.2, 5, 38.5), (0.35, 0.80, 0.45), "Type-C dual driver 83.2 x 38.5"),
    "USB hub": ((-40, 74, 10), (40, 5, 25), (0.70, 0.45, 0.90), "VL817 4-port, est. 40 x 25"),
    "USB audio + mic": ((-78, 74, 10), (30, 5, 25), (0.95, 0.55, 0.75), "USB TO AUDIO, est. 30 x 25"),
    "speaker L": ((-95, 72, -12), (24, 5, 15), (0.60, 0.60, 0.62), "8 ohm 1 W, 24 x 15"),
    "speaker R": ((-95, -72, -12), (24, 5, 15), (0.60, 0.60, 0.62), ""),
}
FRAME = {  # the safety glasses and the printed bar, for context
    "printed front bar": ((27, 0, 12), (8, 132, 6), (0.16, 0.17, 0.19)),
    "temple L": ((-55, 70, 4), (130, 3, 10), (0.16, 0.17, 0.19)),
    "temple R": ((-55, -70, 4), (130, 3, 10), (0.16, 0.17, 0.19)),
    "bridge L": ((14, 68, 8), (28, 4, 10), (0.16, 0.17, 0.19)),
    "bridge R": ((14, -68, 8), (28, 4, 10), (0.16, 0.17, 0.19)),
}


def xml():
    box = lambda name, c, s, rgb, a=1.0: (f'<geom name="{name}" type="box" pos="{c[0] / 1e3} {c[1] / 1e3} {c[2] / 1e3 + 0.15}" '
                                         f'size="{s[0] / 2e3} {s[1] / 2e3} {s[2] / 2e3}" rgba="{rgb[0]} {rgb[1]} {rgb[2]} {a}"/>')
    geoms = "".join(box(n, c, s, rgb) for n, (c, s, rgb, _) in PARTS.items()) + "".join(box(n, c, s, rgb) for n, (c, s, rgb) in FRAME.items())
    geoms += box("shield", (37, 0, 0), (1, 136, 44), (0.8, 0.9, 1.0), 0.18)  # clear polycarbonate in front of the optics
    geoms += '<geom type="ellipsoid" pos="-0.085 0 0.14" size="0.095 0.075 0.11" rgba=".85 .72 .62 .35"/>'  # a head, for scale
    geoms += "".join(f'<geom type="sphere" pos="0 {y / 1e3} 0.15" size="0.012" rgba="1 1 1 1"/><geom type="sphere" pos="0.008 {y / 1e3} 0.15" size="0.006" rgba=".1 .1 .1 1"/>' for y in (IPD / 2, -IPD / 2))
    return f"""<mujoco model="arglass_hardware">
<visual><global offwidth="1600" offheight="1000"/><headlight ambient=".5 .5 .5" diffuse=".7 .7 .7" specular=".1 .1 .1"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1=".93 .94 .96" rgb2=".75 .77 .80" width="64" height="64"/></asset>
<worldbody><light pos=".3 -.3 .6" dir="-.4 .4 -.8"/><geom type="plane" size=".5 .5 .01" rgba=".88 .89 .9 1"/>{geoms}</worldbody>
</mujoco>"""


def shot(model, name, azimuth, elevation, distance, title):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (-0.03, 0, 0.15), distance, azimuth, elevation
    renderer = mujoco.Renderer(model, 1000, 1600)
    renderer.update_scene(data, cam)
    image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    cv2.putText(image, title, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    y = 84
    for part, (_, size, rgb, note) in PARTS.items():
        if not note:
            continue
        cv2.rectangle(image, (24, y - 16), (48, y + 4), tuple(int(255 * c) for c in rgb[::-1]), -1)
        cv2.putText(image, f"{part.replace(' L', '')}: {note}", (58, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        y += 28
    cv2.putText(image, "dark = safety-glasses frame and printed bar; pale sheet = clear shield; layout study, not CAD", (24, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"{name}.png"), image)
    print(OUT / f"{name}.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "hardware.xml").write_text(xml())
    model = mujoco.MjModel.from_xml_string(xml())
    shot(model, "hardware_front", 150, -12, 0.42, "AR Glass, minimum build: front")
    shot(model, "hardware_side", 90, -8, 0.42, "AR Glass, minimum build: left side")
    shot(model, "hardware_top", 180, -89, 0.42, "AR Glass, minimum build: top")
    front = sum(s[0] * s[1] * s[2] for n, (c, s, _, _) in PARTS.items() if c[0] > 0)
    print(f"parts in front of the eyes: {sum(1 for c, *_ in PARTS.values() if c[0] > 0)}; on the temples: {sum(1 for c, *_ in PARTS.values() if c[0] <= 0)}")
