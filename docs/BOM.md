# AR Glass — what to order (custom build, 3D-printed clip-on)

## Minimum set: 6 electronic parts, 2 cables to the Mac

Every requirement, nothing else. See them placed: `uv run python -m sim.hardware_view`.

| # | Part | Covers | ¥ |
|---|---|---|---|
| 1 | Binocular birdbath module with Type-C dual driver | 2 displays | ~4 000 (overseas guide price; ask China price) |
| 2 | Synchronised dual-lens mono camera, one USB | 2 stereo cameras, depth | 400 |
| 3 | Strip colour camera, 8.5 mm wide | Centre camera, video | 138 |
| 4 | USB audio board with onboard mic and speaker output | Microphone, drives the speakers | 43 |
| 5 | 2 cavity speakers, 8 Ω 1 W | 2 speakers | 12 |
| 6 | USB 3.0 4-port hub module | One cable for 2, 3 and 4 | 40–68 |

### With the parts already owned (2 × ESP32-P4-Pico, 2 × OV5647, 2 × speakers)

| # above | Now | Status |
|---|---|---|
| 3 centre camera | ESP32-P4-Pico + OV5647 | Tested: 800 × 800 at 20 pictures/s over the USB-C serial cable (`tools/p4_stream.py`). Colour and focus untuned |
| 4 audio board | The ES8311 chip on each P4 board; one speaker per board | Codec starts; sound and microphone not confirmed |
| 5 speakers | Owned | — |
| new: motion sensor | ICM-42688 breakout, ¥29, wired to a P4 board (I2C) | **Buy.** Simulation (`sim/latency.py`): at a 60°/s head turn and 100 ms delay, overlays are 6.8° off without it, 0.9° with it |

Still to buy: part 1 (displays), part 2 (synchronised stereo camera), part 6 (hub), the motion sensor.
Do not use the two OV5647 as the stereo pair: two separate boards are not synchronised and the
sensor is rolling shutter, so depth breaks when the head or a hand moves.

Removed from the earlier list, and why:

| Removed | Why it can go |
|---|---|
| ESP32-S3 | The owned ESP32-P4 boards do its job. The motion sensor is back in: see above |
| PAM8403 amplifier | The audio board has a speaker output. Add only if too quiet |
| USB-C dock, HDMI cable | The Type-C driver takes DisplayPort straight from the Mac |
| Second USB 2.0 hub | Three devices fit one 4-port hub |
| Custom PCB, battery, separate power supply | Everything runs from the Mac's two USB-C ports, about 4 W total |

One part fewer is possible: a **colour** stereo camera (Waveshare OS02G10 Stereo, ¥314, 62 mm
baseline) does stereo and video at once and removes part 3. Not recommended: it is rolling
shutter, so depth smears when the head moves, and it breaks your requirement of a centre camera.

Mechanical minimum: one pair of safety glasses, one printed front bar, two printed temple pods,
one clear polycarbonate shield.

---

Built from parts, not from finished glasses. Prices in CNY unless marked. Taobao prices come
from a mirror site and may differ in the app; Waveshare prices are live from waveshare.net;
US$ prices are overseas listings used as a guide. Nothing was checked at a Huaqiangbei counter.

## 1. Displays: buy the two eyes as one matched module

| | Option 1 (recommended) | Option 2 | Option 3 |
|---|---|---|---|
| What | Binocular birdbath module, 0.49" 1920 × 1080 × 2, with **Type-C double driver board** | Binocular birdbath module, Sony ECX335 0.71" × 2, with dual HDMI board | Two single-eye kits, one HDMI board each |
| Guide price | US$558 | US$569–579 | not found as a pair |
| Field of view | 39.8° | 50° | — |
| Brightness | 1800 nits typical, 3000 max | 3000 max | — |
| Input | USB-C DisplayPort | HDMI | 2 × HDMI |
| How the Mac sees it | One monitor. 2D: same image in both eyes. 3D: image split left / right, up to 3840 × 1920 at 75 Hz, toggled with a button (from the driver datasheet DM-ADTTR-034; confirm it is the board supplied) | **Not stated anywhere. Ask.** | Two monitors, one per eye |
| Power | 5 V, about 0.5 W per panel | 0.8–1.3 W per eye, voltage not stated | — |
| Weight | not stated | 23 g per eye | — |
| Eye relief / eyebox | **not stated: ask** | 14 mm / 8 × 8 mm | — |

Why a matched module: the two optics come pre-aligned to each other on one bar (63 mm between
eyes). Aligning two loose birdbath optics by hand to a fraction of a degree is the hardest job
in the whole build; a printed bracket cannot do it.

Sellers of these modules are Shenzhen companies (the overseas listings are theirs). Search
`ECX335`, `0.49寸 Micro OLED`, `AR眼镜 模组`, `Micro OLED 驱动板 HDMI` and message them. Cheap
listings at ¥172 and ¥431 have no specifications and no sales: do not rely on them.

## 2. Everything else

| # | Requirement | Part | ¥ | Where | Chinese search |
|---|---|---|---|---|---|
| 2 | 2 cameras, stereo and depth | HBVCAM dual OV9281, synchronised, mono global shutter, USB 3.0, 2560 × 720 at 60, 100° | 400–409 | Taobao, HBVCAM shop | OV9281 双目 USB |
| 2b | alternative | Waveshare AR0144 Stereo USB Camera (A): 52 mm baseline, 66 × 30 mm, 15 g, global shutter | 373 | waveshare.net | 微雪 AR0144 双目 |
| 3 | Centre camera | Waveshare OV5693 5MP USB Camera (B): 8.5 × 60 mm strip, 75°, autofocus | 138 | waveshare.net | 微雪 OV5693 USB摄像头 |
| 4 | Microphone + audio out | Waveshare USB TO AUDIO: onboard mic, speaker header, driver-free on macOS | 43 | waveshare.net | 微雪 USB声卡 |
| 5 | 2 speakers | Cavity speaker 8 Ω 1 W, about 24 × 15 mm, × 2 | 6 each | Taobao / Huaqiangbei | 腔体喇叭 8欧1W 2415 |
| 6 | Amplifier, if #4 is too quiet | PAM8403 2 × 3 W board | 1–3 | Huaqiangbei | PAM8403 功放板 |
| 7 | Hub | VL817 USB 3.0 4-port module (+ CH334 USB 2.0 4-port, ¥7, if more ports are needed) | 40–68 | Taobao / Huaqiangbei | VL817 HUB 模块 |
| 8 | Motion sensor | ICM-42688 breakout | 29 | Taobao / Huaqiangbei | ICM-42688 模块 |
| 9 | MCU for #8, buttons, brightness | ESP32-S3 board | 15–30 | Huaqiangbei | ESP32-S3 开发板 |
| 10 | Base | Clear safety glasses, flat temple arms, × 2 (one to cut) | 15 each | Huaqiangbei | 透明 护目镜 防冲击 |
| 11 | Cables | USB-C full-featured 2 m × 2; 15 cm USB leads × 5; thin silicone wire | ~80 | Huaqiangbei | 全功能 Type-C 线; 硅胶线 30AWG |
| 12 | Mounting | M2 screws and heat-set inserts, VHB tape, zip ties, black card, 1 mm clear polycarbonate sheet | ~50 | Huaqiangbei | M2 热熔铜螺母; PC板 1mm 透明 |
| 13 | Tools | Calipers; soldering iron if the makerspace has none | — | — | 数显卡尺 |

Rough total: displays about ¥4 000 at the overseas guide price (ask for the China price), everything else about ¥900.

## 3. Ask the display seller before paying

1. **Eye relief and eyebox** in mm. See "the safety-glasses problem" below: this decides the mechanical design.
2. In 3D mode, does each eye get its own half of a 3840 × 1080 image? Over one cable?
3. Supply voltage and current of the driver board. Can it run from USB 5 V?
4. Board dimensions, flat-cable length between board and panels, and total weight.
5. Distance between the two eyes: fixed 63 mm or adjustable?
6. A dimensioned drawing or STEP file of the optics. Without it the bracket is designed from caliper measurements.

And the stereo-camera seller: distance between the lenses in mm, and are the lenses on a rigid
board (required) or on loose flex cables (calibration will not hold).

## 4. The safety-glasses problem

Birdbath optics must sit close to the eye. The one module that publishes it gives **14 mm eye
relief with an 8 × 8 mm eyebox**. A safety-glasses lens is already about 15–20 mm from the eye.
Optics clipped on the outside of that lens would be 30 mm or more away: the picture is cut off
or disappears.

Three ways through, in order of preference:

1. **The optics take the lens position.** Use the safety-glasses frame and temple arms, remove
   or cut away the lens in front of the eyes, mount the module there, and put a flat clear
   polycarbonate shield in front of the optics for protection. This is why the list has two
   pairs of glasses and a polycarbonate sheet.
2. **Find long-eye-relief optics** (25 mm or more). Ask every seller; they exist but are rarer and larger.
3. **Measure first.** Hold the module in front of your own safety glasses at the counter. If the
   full picture is visible, a plain clip-on works and option 1 is not needed.

Do not design or print the bracket before this is settled.

## 5. Cables

```
Mac USB-C port 1 ── display driver board (DisplayPort; HDMI through a dock for option 2)
Mac USB-C port 2 ── hub ──┬── stereo camera
                          ├── centre camera
                          ├── USB audio ── mic, amplifier, 2 speakers
                          └── ESP32-S3 ── motion sensor, buttons
```

Two cables for the prototype. One cable later, with a custom board.

## 6. Printed parts (after the parts are measured)

| Part | Holds | Material |
|---|---|---|
| Front bar | Display module, stereo camera above it, centre camera at the nose, all rigid to each other | PLA, printed as one piece |
| Frame clips | Front bar to the safety-glasses frame, removable | PLA |
| Shield holder | Polycarbonate sheet in front of the optics | PLA |
| Temple pods × 2 | Speaker near each ear; hub and audio board on one side, driver board on the other, for balance | PLA |
| Light hood | Black cover above and beside the optics against stray light | PLA, black, or resin |

Rule that drives the design: cameras and optics on **one rigid printed piece**. Calibration
holds only while their relative position does not change.

Estimated weight on the face: optics 46 g + cameras 25 g + bar and clips 30 g = about 100 g at
the front, boards and speakers 50 g on the temples. Heavy on the nose: plan a head strap.

## Not verified

- China price and stock of any binocular module.
- 3D behaviour of the dual HDMI board; eye relief of the 0.49" module.
- Three cameras plus audio together on a Mac. The stereo camera on USB 3.0 is the mitigation.
- Dimensions of the Taobao hub, audio and speaker parts; every Taobao price.
