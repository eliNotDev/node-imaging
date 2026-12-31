#include "camera_ctrl.h"
#include "board_freenove_s3.h"
#include "config_loader.h"

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "camera_ctrl";
static volatile bool s_exposure_locked = false;

esp_err_t camera_ctrl_init(void) {
    camera_config_t cfg = {
        .pin_pwdn = CAM_PIN_PWDN,
        .pin_reset = CAM_PIN_RESET,
        .pin_xclk = CAM_PIN_XCLK,
        .pin_sccb_sda = CAM_PIN_SIOD,
        .pin_sccb_scl = CAM_PIN_SIOC,
        .pin_d7 = CAM_PIN_D7,
        .pin_d6 = CAM_PIN_D6,
        .pin_d5 = CAM_PIN_D5,
        .pin_d4 = CAM_PIN_D4,
        .pin_d3 = CAM_PIN_D3,
        .pin_d2 = CAM_PIN_D2,
        .pin_d1 = CAM_PIN_D1,
        .pin_d0 = CAM_PIN_D0,
        .pin_vsync = CAM_PIN_VSYNC,
        .pin_href = CAM_PIN_HREF,
        .pin_pclk = CAM_PIN_PCLK,
        .xclk_freq_hz = XCLK_HZ,
        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,
        .pixel_format = PIXFORMAT_JPEG,
        .frame_size = FRAMESIZE_SVGA,   /* 800 x 600 */
        .jpeg_quality = JPEG_QUALITY,
        .fb_count = 2,
        .fb_location = CAMERA_FB_IN_PSRAM,
        .grab_mode = CAMERA_GRAB_LATEST,
    };

    esp_err_t err = esp_camera_init(&cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_camera_init failed: %s", esp_err_to_name(err));
        return err;
    }

    sensor_t *s = esp_camera_sensor_get();
    if (s != NULL) {
        ESP_LOGI(TAG, "Sensor PID=0x%04x", s->id.PID);
        s->set_vflip(s, CAM_VFLIP);
        s->set_hmirror(s, CAM_HMIRROR);
        s->set_whitebal(s, 1);
        s->set_awb_gain(s, 1);
        s->set_exposure_ctrl(s, 1);
        s->set_gain_ctrl(s, 1);
        s->set_bpc(s, 1);
        s->set_wpc(s, 1);
        s->set_lenc(s, 1);
        s->set_raw_gma(s, 1);
    }

    /* Warm up 10 frames so AE/AWB stabilizes before the first streamed capture. */
    for (int i = 0; i < 10; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (fb != NULL) {
            esp_camera_fb_return(fb);
        }
        vTaskDelay(pdMS_TO_TICKS(30));
    }

    ESP_LOGI(TAG, "OV5640 initialized: 800x600 JPEG Q=%d XCLK=%d Hz", JPEG_QUALITY, XCLK_HZ);
    return ESP_OK;
}

camera_fb_t *camera_ctrl_capture(void) {
    return esp_camera_fb_get();
}

void camera_ctrl_return(camera_fb_t *fb) {
    if (fb != NULL) {
        esp_camera_fb_return(fb);
    }
}

void camera_ctrl_set_exposure_lock(bool locked) {
    sensor_t *s = esp_camera_sensor_get();
    if (s == NULL) {
        return;
    }
    int enable_auto = locked ? 0 : 1;
    s->set_exposure_ctrl(s, enable_auto);
    s->set_gain_ctrl(s, enable_auto);
    s->set_awb_gain(s, enable_auto);
    s_exposure_locked = locked;
    ESP_LOGI(TAG, "Exposure/AWB lock: %s", locked ? "LOCKED" : "AUTO");
}

bool camera_ctrl_is_exposure_locked(void) {
    return s_exposure_locked;
}
