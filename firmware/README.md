# Firmware for the ESP32-P4-Pico (Waveshare)

Toolchain: ESP-IDF v6.1.1 in `~/esp/esp-idf`. Board examples: `~/esp/ESP32-P4-Platform`.
This chip is revision 1.3, so every build needs the legacy profile shown below.

## Camera test over the serial cable (`p4_cam_serial/`)

Built inside the Waveshare tree because it reuses their camera helper component:
`~/esp/ESP32-P4-Platform/examples/esp-idf/90_cam_serial` (this folder is a copy of its sources).

```
. ~/esp/esp-idf/export.sh
cd ~/esp/ESP32-P4-Platform/examples/esp-idf/90_cam_serial
idf.py -B build-rev1_3 -D SDKCONFIG=build-rev1_3/sdkconfig -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;../../../config/esp32p4_rev1_3.defaults" set-target esp32p4 build
idf.py -B build-rev1_3 -p /dev/cu.usbmodemXXXX -b 921600 flash
cd <ARGlass> && uv run python tools/p4_grab.py /dev/cu.usbmodemXXXX --count 3
```

Pictures arrive at 115200 baud, about 3 s each. It is a test of sensor, ribbon and lens, not the video path.

## Speaker test

Waveshare example `12_I2SCodec`, same build line. Plays a melody through the ES8311 codec and the 2-pin speaker plug.
