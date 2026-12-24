"""Work guidance: a task is a list of steps, each one "bring your hand to this object".

The state machine lives on the computer. It turns what perception found (objects and the hand,
in 3D) into a short list of things to show. Design rule for a 40 degree display: show only the
current step, anchored to the object it is about; never a full-screen panel.
"""
import numpy as np

TOUCH = 0.09  # metres between fingertip and object centre that counts as "reached"
DWELL = 4  # frames it must stay there, so a hand passing by does not tick the step


class Task:
    def __init__(self, steps):
        self.steps = steps  # [(object label, instruction)]
        self.index = 0
        self.held = 0

    @property
    def done(self):
        return self.index >= len(self.steps)

    def update(self, objects):
        """objects: perception output for one frame -> list of guidance items (3D, left-camera frame)."""
        found = {o["label"]: o for o in objects}
        hand = found.get("hand")
        items = []
        if hand:
            items.append(dict(kind="hand", at=hand["centre"], colour="hand"))
        for label, _ in self.steps[:self.index]:  # finished steps keep a small tick
            if label in found:
                items.append(dict(kind="tick", at=self._above(found[label]), colour="done"))
        if self.done:
            last = found.get(self.steps[-1][0])
            if last:
                items.append(dict(kind="panel", at=self._above(last), text=["TASK COMPLETE"], colour="done"))
            return items
        label, instruction = self.steps[self.index]
        target = found.get(label)
        if not target:
            self.held = 0
            return items  # target not in view: a real UI would show an edge arrow here
        lines = [f"STEP {self.index + 1}/{len(self.steps)}", instruction]
        if hand:
            gap = float(np.linalg.norm(np.array(hand["centre"]) - np.array(target["centre"])))
            lines.append(f"hand {gap * 100:.0f} cm away")
            items.append(dict(kind="arrow", at=hand["centre"], to=target["centre"], colour="target"))
            self.held = self.held + 1 if gap < TOUCH else 0
            if self.held >= DWELL:
                self.index, self.held = self.index + 1, 0
        items.append(dict(kind="target", at=target["centre"], colour="target"))
        items.append(dict(kind="panel", at=self._above(target), text=lines, colour="target"))
        return items

    @staticmethod
    def _above(obj):
        x, y, z = obj["centre"]
        return [x, y - obj["size"][1] / 2 - 0.035, z]  # y points down in the camera frame
