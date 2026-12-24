// Camera stream without Wi-Fi: grab frames from the MIPI camera, JPEG-encode them, and send them up
// the console UART at BAUD as "@@FR" + 4-byte little-endian length + JPEG. The Mac side is
// ARGlass/tools/p4_stream.py.
// shortcut: the USB-C is a serial bridge, a few frames per second at best; move to the P4
// high-speed USB port (UVC) when real video rate is needed.
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include "driver/uart.h"
#include "driver/uart_vfs.h"
#include "esp_check.h"
#include "esp_log.h"
#include "example_video_common.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define NBUF 2
#define QUALITY 30
#define BAUD 4000000
static const char *TAG = "cam_serial";

void app_main(void)
{
    // Without a driver the console drops characters when the camera pipeline is busy. With it, writes block until sent.
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 2048, 16384, 0, NULL, 0));
    uart_vfs_dev_use_driver(UART_NUM_0);
    ESP_ERROR_CHECK(example_video_init());
    int fd = open(ESP_VIDEO_MIPI_CSI_DEVICE_NAME, O_RDWR);
    if (fd < 0) {
        ESP_LOGE(TAG, "no camera device: check the ribbon cable and its orientation");
        return;
    }
    struct v4l2_format format = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE};
    ESP_ERROR_CHECK(ioctl(fd, VIDIOC_G_FMT, &format));
    uint32_t w = format.fmt.pix.width, h = format.fmt.pix.height, fourcc = format.fmt.pix.pixelformat;
    ESP_LOGI(TAG, "camera %" PRIu32 "x%" PRIu32 " format %c%c%c%c", w, h, (char)fourcc, (char)(fourcc >> 8), (char)(fourcc >> 16), (char)(fourcc >> 24));

    struct v4l2_requestbuffers req = {.count = NBUF, .type = V4L2_BUF_TYPE_VIDEO_CAPTURE, .memory = V4L2_MEMORY_MMAP};
    ESP_ERROR_CHECK(ioctl(fd, VIDIOC_REQBUFS, &req));
    uint8_t *frame[NBUF];
    uint32_t frame_size = 0;
    for (int i = 0; i < NBUF; i++) {
        struct v4l2_buffer buf = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, .memory = V4L2_MEMORY_MMAP, .index = i};
        ESP_ERROR_CHECK(ioctl(fd, VIDIOC_QUERYBUF, &buf));
        frame[i] = mmap(NULL, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
        frame_size = buf.length;
        ESP_ERROR_CHECK(ioctl(fd, VIDIOC_QBUF, &buf));
    }
    example_encoder_handle_t encoder = NULL;
    uint8_t *jpeg = NULL;
    uint32_t jpeg_cap = 0;
    if (fourcc != V4L2_PIX_FMT_JPEG) {
        example_encoder_config_t cfg = {.width = w, .height = h, .pixel_format = fourcc, .quality = QUALITY};
        ESP_ERROR_CHECK(example_encoder_init(&cfg, &encoder));
        ESP_ERROR_CHECK(example_encoder_alloc_output_buffer(encoder, &jpeg, &jpeg_cap));
    }
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    ESP_ERROR_CHECK(ioctl(fd, VIDIOC_STREAMON, &type));

    ESP_LOGI(TAG, "switching to %d baud, binary frames from here", BAUD);
    uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(200));
    esp_log_level_set("*", ESP_LOG_NONE);  // a log line inside a frame would corrupt it
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0, BAUD));

    for (;;) {
        struct v4l2_buffer buf = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, .memory = V4L2_MEMORY_MMAP};
        if (ioctl(fd, VIDIOC_DQBUF, &buf) != 0) {
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        const uint8_t *out = frame[buf.index];
        uint32_t size = buf.bytesused;
        if (encoder && example_encoder_process(encoder, frame[buf.index], frame_size, jpeg, jpeg_cap, &size) == ESP_OK) {
            out = jpeg;
        }
        uart_write_bytes(UART_NUM_0, "@@FR", 4);
        uart_write_bytes(UART_NUM_0, &size, 4);
        uart_write_bytes(UART_NUM_0, out, size);  // blocks until queued: the serial line sets the frame rate
        ioctl(fd, VIDIOC_QBUF, &buf);
    }
}
