"""From a 3D object to the pixels each eye must see.

A see-through display is drawn for the EYE, not for the camera. The eye sits a few centimetres
from the cameras, so a box drawn at the camera's pixel coordinates lands in the wrong place, and
by a different amount at every distance (parallax). Projecting the 3D position through each
eye's own model removes that error. It is also why depth is needed at all.
"""
import numpy as np


def overlays(objects, rig):
    """-> {eye name: [dict(label, box [u0, v0, u1, v1], distance m)]} in display pixels."""
    out = {"eye_l": [], "eye_r": []}
    for obj in objects:
        centre = np.array(obj["centre"])
        half_w, half_h = obj["size"][0] / 2, obj["size"][1] / 2
        corners = centre + np.array([[-half_w, -half_h, 0], [half_w, half_h, 0]])  # a flat card facing the viewer
        for eye in out:
            view = rig.views[eye]
            uv = view.project(view.from_left(corners))
            if not np.all(np.isfinite(uv)):
                continue
            (u0, v0), (u1, v1) = uv
            if u1 < 0 or v1 < 0 or u0 > view.width or v0 > view.height:
                continue  # outside this eye's field of view
            out[eye].append(dict(label=obj["label"], box=[float(u0), float(v0), float(u1), float(v1)],
                                 distance=float(np.linalg.norm(centre))))
    return out


def annotate(items, rig):
    """Guidance items anchored to 3D points -> {eye: [dict(kind, uv, uv2, text, colour)]} in display pixels.

    Each eye gets its own projection, so a label sits at the same depth as the thing it describes
    and the two eyes fuse it there, instead of floating at a fixed distance.
    """
    out = {"eye_l": [], "eye_r": []}
    for item in items:
        points = np.array([item["at"], item.get("to", item["at"])], float)
        for eye in out:
            view = rig.views[eye]
            uv = view.project(view.from_left(points))
            if np.all(np.isfinite(uv)):
                out[eye].append(dict(kind=item["kind"], uv=uv[0].tolist(), uv2=uv[1].tolist(), text=item.get("text", []), colour=item.get("colour", "white")))
    return out
