# AR Glass

Tethered AR glasses: sensors and displays on the head, all computing on a Mac (later a Snapdragon). Built in Shenzhen and shown, exposed PCBs and all, at the PowerHouse Christmas demo day 2026.

![The prototype: two camera boards on a glasses frame](docs/photos/glasses.jpg)

<p>
  <img src="docs/photos/portrait.jpg" width="49%" alt="Wearing the prototype at PowerHouse">
  <img src="docs/photos/post.jpg" width="35%" alt="PowerHouse post about the demo">
</p>

## What it does today

- Two ESP32-P4 boards with OV5647 cameras on the frame, each sending JPEG pictures up a USB-C serial cable.
- The Mac finds hands and people in each eye's picture and works out depth between the two (`tools/p4_stereo.py`).
- A MuJoCo simulator of the full glasses, with displays, measures what the wearer would see before the optics are bought.

![Simulator: both eyes through the display, stereo pair, depth and detections](docs/photos/sim.jpg)

Purpose: guide a person through a job, with instructions attached to the real objects and the system knowing where the hands are.

## Run it

```
uv sync
uv run python -m sim.run       # pictures in out/, numbers on the terminal
uv run pytest -s
```

With the two camera boards plugged in:

```
uv run python -m tools.p4_stereo PORT_A:180 PORT_B:180 --baseline 0.065   # http://localhost:8080
```

## Where things are

- `docs/ARCHITECTURE.md`: data path, layers, simulator results and their limits
- `docs/BOM.md`: what to order and from where
- `arglass/`: rig model, link, perception, display projection, compute loop
- `sim/`: MuJoCo glasses and room
- `firmware/`: ESP32-P4 camera firmware
- `tools/`: live camera stream and stereo depth
- `models/`: MediaPipe hand and object models (Apache-2.0)

![Layout study of the minimum build](docs/photos/layout.jpg)

![The glasses in hand, with the two camera views and depth on the laptop](docs/photos/bench.jpg)

## Demo day

![Presenting at PowerHouse](docs/photos/demo.jpg)
![The room](docs/photos/room.jpg)
