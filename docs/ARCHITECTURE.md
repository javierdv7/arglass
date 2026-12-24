# AR Glass — architecture

## The data path, corrected

Requested: sensors → MCU → PC → MCU → display.
Built: **video never touches the MCU.**

| Stream | Rate | Why not through an MCU |
|---|---|---|
| Stereo cameras, 2560 × 720 at 60 fps MJPEG | 50–150 Mbit/s | An ESP32-S3 has full-speed USB: 12 Mbit/s |
| Colour camera, 1080p30 MJPEG | 10–30 Mbit/s | same |
| Two displays, 3840 × 1080 at 60 Hz | about 6 Gbit/s | DisplayPort only |
| Motion sensor, 1 kHz | 0.1 Mbit/s | this is the MCU's job |

```
                         GLASSES                                   COMPUTER (Mac now, Snapdragon later)
  stereo camera (2 lenses, synced) ──USB 3──┐
  colour camera (nose bridge) ──────USB 2──┤
  USB audio (mic) ──────────────────USB 2──┼── hub ──── USB ─────►  perception: depth, detection, tracking
  MCU + motion sensor ──────────────USB 2──┘                        │
                                                                    ▼
  2 birdbath displays + 2 speakers ◄──── USB-C DisplayPort ◄─────  renderer: one 3840 × 1080 side-by-side image
```

The MCU keeps the low-rate, timing-critical work: motion sensor at 1 kHz with timestamps,
buttons, brightness. It is a USB device beside the cameras, not a gateway in front of them.

When the computer becomes a Snapdragon board, the left column stays as it is: cameras move from
USB to MIPI CSI, displays from DisplayPort to MIPI DSI, and the same software runs.

## Requirements → parts

| Requirement | Part | Note |
|---|---|---|
| 2 cameras, one per eye, stereo and depth | One synchronised dual-lens mono global-shutter USB module | Two separate USB cameras are **not** synchronised: with the head moving, left and right would be taken at different instants and depth would be wrong |
| 1 centre camera, video and streaming | Strip-type colour USB camera, 8.5 mm wide | Fits the nose bridge |
| 1 microphone | USB audio board with onboard mic | Driver-free on macOS |
| 2 speakers | In the display glasses (option A) or 2 small cavity speakers on the USB audio board (option B) | |
| 2 birdbath displays | Option A: finished birdbath glasses. Option B: bare binocular kit | See `BOM.md` |
| Head motion | ICM-42688 on a USB microcontroller | Phase 2 |

## Software layers (`arglass/`)

| Layer | File | Does | Replace when |
|---|---|---|---|
| Rig | `rig.py` | Every camera and eye as a pinhole model in one frame | Real calibration replaces simulated values |
| Link | `link.py` | Framing: JSON header + binary blobs over a socket | Never, same over USB network or Wi-Fi |
| Perception | `perception.py` | Stereo depth, object detection, 3D position | Colour-blob detector → neural detector |
| Display | `display.py` | 3D position → pixels for each eye | Flat boxes → 3D render |
| Compute | `compute.py` | The loop on the computer | Moves to the Snapdragon unchanged |

## Simulator (`sim/`)

MuJoCo room with a head that carries the same five viewpoints as the real glasses: two stereo
cameras 120 mm apart, one colour camera, and two eye cameras behind the displays. The eye
cameras are the measuring instrument: they show what the wearer would see, which no real
prototype can record.

```
uv sync
uv run python -m sim.run       # pictures in out/, numbers on the terminal
uv run pytest -s
```

Measured (40 frames, head sweeping ±14°, objects at 0.55–1.3 m, JPEG quality 80, over a real TCP socket to a second process):

| | Result |
|---|---|
| Objects drawn where an eye could see them | 193 of 193 |
| Overlay position error, with stereo depth | mean 0.19°, worst 0.48° |
| Same overlays without depth (direction only) | mean 2.08°, worst 3.14° |
| Distance error | mean 42 mm, worst 58 mm |
| Uplink | 109 kB per frame = 27 Mbit/s at 30 fps |
| Downlink | 2 kB per frame (overlay list, not video) |
| Round trip | 45 ms, almost all of it compute; stereo matching dominates |

What that says:
- Depth is worth a factor of ten in alignment. This is the case for the stereo pair.
- 27 Mbit/s fits USB and Wi-Fi 5. The link is not the bottleneck; compute is.
- 45 ms is about two frames late. On real glasses a box will trail when the head turns; the
  motion sensor (phase 2) exists to correct for that.

What the simulator does **not** tell you:
- Lenses here are perfect pinholes. Real wide lenses distort and must be calibrated.
- The eye position is known exactly. On a face it is found by calibration and shifts when the glasses slip.
- Surfaces are speckled so stereo matching works. Plain real walls and tables give holes in the depth.
- The detector is a colour threshold. A neural detector is slower and its boxes jitter.
- No motion blur, exposure or noise, and both stereo images are taken at the same instant.

## Hands and work guidance

Purpose of the product: guide a person through a job, with instructions attached to the real
objects and the system knowing where the hands are.

No extra hardware. The stereo pair that gives depth also gives the hands; mono global-shutter
sensors are the usual choice for this because they do not smear a moving hand.

What it changes in the build:

| Item | Change |
|---|---|
| Stereo camera lens | Wide, 100° or more. Hands work low and close, at the edge of the view |
| Stereo camera mounting | Tilt 15–20° downward. Looking straight ahead, hands at a bench are out of frame |
| Lighting | Works in normal light. For dim workplaces add two 850 nm IR LEDs beside the cameras (the mono sensors see IR); not in the minimum set |
| Display field of view | 40° is narrow. Guidance must sit on or beside the object, one step at a time, with an edge arrow when the target is out of view |

Software added:

| File | Does |
|---|---|
| `arglass/guidance.py` | A task = list of steps "bring the hand to this object". Ticks a step when the fingertip stays within 9 cm of the target for 4 frames |
| `arglass/display.py`, `annotate()` | Places panels, arrows, ticks and the hand marker at 3D points, separately for each eye, so they appear at the object's own depth |
| `sim/world.py` | A simulated arm and fingertip that performs the task |

Measured (150 frames, 3-step task, arm moving in front of the objects):

| | Result |
|---|---|
| Task | completed, steps ticked at frames 23, 76, 124 |
| Fingertip found | 150 of 150 frames |
| Fingertip 3D error | mean 13 mm, worst 26 mm |
| Object overlay error | mean 0.47° (was 0.19° on an empty table: the arm hides parts of objects) |
| Object distance error | mean 48 mm, worst 152 mm |

What is a stand-in, and what replaces it on real hardware:

| In the simulator | On real hardware |
|---|---|
| Fingertip = a magenta ball found by colour | MediaPipe Hands (Apache-2.0): 21 keypoints per hand, run on both stereo images, each keypoint triangulated. Gives fingers, pinch, grip, both hands |
| Objects = coloured shapes found by colour | Neural detector, or printed markers on tools and parts for exact identity |
| Task typed into the code | Task file per job: steps, target object, text, optional picture |

Known weaknesses seen in the run:
- A label placed above its object can land on top of a bright object behind it and become unreadable. Placement needs to look at what is behind.
- When the arm covers an object its position jumps. Positions need smoothing over time.
- Black cannot be drawn: OLED black is transparent. Panels are outlines and bright text only, and are hard to read against bright backgrounds.

## Head movement and delay (`sim/latency.py`)

Boxes reach the eyes later than the cameras saw the scene. If the head turned meanwhile, they
are drawn where the object was. Mean overlay error in degrees (an object 5 cm wide at 70 cm
spans 4°); the head turns about the neck, 10 cm behind the cameras:

| Head turn | Delay | No correction | Gyro correction | Perfect head tracking |
|---|---|---|---|---|
| still | any | 0.18 | 0.18 | 0.18 |
| 30°/s | 45 ms | 1.56 | 0.27 | 0.19 |
| 60°/s | 45 ms | 3.18 | 0.54 | 0.28 |
| 120°/s | 45 ms | 6.16 | 0.85 | 0.25 |
| 60°/s | 100 ms | 6.83 | 0.93 | 0.26 |
| 120°/s | 100 ms | 13.50 | 1.67 | 0.26 |

Conclusion: a gyro on the glasses is required, not optional. It removes about 85% of the error
for ¥29. What is left comes from the cameras shifting sideways as the head turns, which only
full head tracking removes. The gyro here is ideal (no noise, no drift, exact timing); 45 ms is
the simulator's own round trip and leaves out camera exposure, USB and display delay.
Picture: `out/latency.png`.

## Real camera and real hands

| File | Does | Checked |
|---|---|---|
| `firmware/p4_cam_serial` | ESP32-P4 + OV5647: JPEG pictures up the USB-C serial cable at 3 Mbaud | 20 pictures/s, 800 × 800, 14 kB each |
| `tools/p4_stream.py` | Shows them in the browser; `--hands 60` adds colour fix and hand tracking | Plain stream yes; with hands not yet (board was unplugged) |
| `arglass/hands.py` | MediaPipe Hands: 21 keypoints per hand, and a rough 3D position from one camera | 2 hands found in a test photo, 21 ms per picture on the Mac |

The simulator still uses the coloured-ball stand-in for the hand: a MuJoCo capsule is not a hand
MediaPipe recognises. The 3D position from one camera depends on the lens field of view, which is
a guess (60°) until the camera is calibrated with a chessboard.
