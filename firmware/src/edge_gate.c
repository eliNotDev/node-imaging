#include "edge_gate.h"
#include "config_loader.h"

#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "jpeg_decoder.h"

static const char *TAG = "edge_gate";

#define EDGE_MAX_W 100
#define EDGE_MAX_H 75
#define EDGE_MAX_PIX (EDGE_MAX_W * EDGE_MAX_H)

static SemaphoreHandle_t s_lock = NULL;
static uint8_t          *s_rgb565_buf = NULL;
static uint8_t          *s_prev_luma = NULL;
static uint8_t          *s_cur_luma = NULL;
static bool              s_has_prev = false;
static uint16_t          s_prev_w = 0;
static uint16_t          s_prev_h = 0;
static int               s_still_streak = 0;

static edge_state_t      s_state = EDGE_IDLE;
static float             s_last_mad = 0.0f;
static float             s_last_sharp = 0.0f;
static uint32_t          s_settle_count = 0;
static uint32_t          s_frames_since_tx = 0;

esp_err_t edge_gate_init(void) {
#if !EDGE_GATE_ENABLE
    ESP_LOGI(TAG, "Edge gate disabled");
    return ESP_OK;
#else
    s_lock = xSemaphoreCreateMutex();
    /* Put small luma buffers in fast internal DRAM (fall back to PSRAM if tight). */
    size_t rgb_sz = (size_t)EDGE_MAX_PIX * 2 + 1024;
    s_rgb565_buf = (uint8_t *)heap_caps_malloc(rgb_sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_prev_luma = (uint8_t *)heap_caps_malloc(EDGE_MAX_PIX, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (s_prev_luma == NULL) {
        s_prev_luma = (uint8_t *)heap_caps_malloc(EDGE_MAX_PIX, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }
    s_cur_luma = (uint8_t *)heap_caps_malloc(EDGE_MAX_PIX, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (s_cur_luma == NULL) {
        s_cur_luma = (uint8_t *)heap_caps_malloc(EDGE_MAX_PIX, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }
    if (s_lock == NULL || s_rgb565_buf == NULL || s_prev_luma == NULL || s_cur_luma == NULL) {
        ESP_LOGW(TAG, "Failed allocating edge buffers; disabling edge gate");
        return ESP_ERR_NO_MEM;
    }
    ESP_LOGI(TAG, "Edge gate ready (1/8-scale JPEG motion/sharpness/settle)");
    return ESP_OK;
#endif
}

void edge_gate_analyze(const uint8_t *jpeg_buf, size_t jpeg_len, edge_result_t *out) {
    if (out == NULL) {
        return;
    }
    out->state = EDGE_IDLE;
    out->mad = 0.0f;
    out->sharpness = 0.0f;
    out->should_tx = true;
    out->just_settled = false;

#if EDGE_GATE_ENABLE
    if (jpeg_buf == NULL || jpeg_len == 0 || s_rgb565_buf == NULL || s_prev_luma == NULL || s_cur_luma == NULL) {
        return;
    }

    esp_jpeg_image_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.indata = (uint8_t *)jpeg_buf;
    cfg.indata_size = (uint32_t)jpeg_len;
    cfg.outbuf = s_rgb565_buf;
    cfg.outbuf_size = (uint32_t)(EDGE_MAX_PIX * 2 + 1024);
    cfg.out_format = JPEG_IMAGE_FORMAT_RGB565;
    cfg.out_scale = JPEG_IMAGE_SCALE_1_8;

    esp_jpeg_image_output_t img;
    memset(&img, 0, sizeof(img));
    if (esp_jpeg_decode(&cfg, &img) != ESP_OK || img.width < 4 || img.height < 4) {
        return;
    }
    uint16_t w = img.width > EDGE_MAX_W ? EDGE_MAX_W : img.width;
    uint16_t h = img.height > EDGE_MAX_H ? EDGE_MAX_H : img.height;
    size_t npix = (size_t)w * (size_t)h;

    const uint16_t *p16 = (const uint16_t *)s_rgb565_buf;
    for (size_t i = 0; i < npix; ++i) {
        uint16_t px = p16[i];
        uint8_t r = (uint8_t)((px >> 11) & 0x1F) << 3;
        uint8_t g = (uint8_t)((px >> 5) & 0x3F) << 2;
        uint8_t b = (uint8_t)(px & 0x1F) << 3;
        s_cur_luma[i] = (uint8_t)((77U * r + 150U * g + 29U * b) >> 8);
    }

    float mad = 0.0f;
    if (s_has_prev && s_prev_w == w && s_prev_h == h) {
        uint32_t diff_sum = 0;
        for (size_t i = 0; i < npix; ++i) {
            diff_sum += (uint32_t)abs((int)s_cur_luma[i] - (int)s_prev_luma[i]);
        }
        mad = (float)diff_sum / (float)npix;
    }

    /* Mean discrete Laplacian magnitude over interior pixels */
    uint32_t lap_sum = 0;
    uint32_t lap_cnt = 0;
    for (uint16_t y = 1; y + 1 < h; ++y) {
        size_t row = (size_t)y * w;
        for (uint16_t x = 1; x + 1 < w; ++x) {
            size_t idx = row + x;
            int lap = 4 * (int)s_cur_luma[idx]
                    - (int)s_cur_luma[idx - 1]
                    - (int)s_cur_luma[idx + 1]
                    - (int)s_cur_luma[idx - w]
                    - (int)s_cur_luma[idx + w];
            lap_sum += (uint32_t)abs(lap);
            lap_cnt++;
        }
    }
    float sharp = lap_cnt > 0 ? ((float)lap_sum / (float)lap_cnt) : 0.0f;

    memcpy(s_prev_luma, s_cur_luma, npix);
    s_prev_w = w;
    s_prev_h = h;
    s_has_prev = true;

    bool just_settled = false;
    bool inc_settle = false;
    edge_state_t next = s_state;
    if (mad >= EDGE_MOVE_THRESH) {
        next = EDGE_MOVING;
        s_still_streak = 0;
    } else if (s_state == EDGE_MOVING) {
        if (mad <= EDGE_SETTLE_THRESH && sharp >= EDGE_MIN_SHARP) {
            s_still_streak++;
            if (s_still_streak >= 2) {
                next = EDGE_SETTLED;
                just_settled = true;
                inc_settle = true;
            }
        } else {
            s_still_streak = 0;
        }
    } else if (s_state == EDGE_SETTLED) {
        next = EDGE_IDLE;
    }

    /* Transmit on settle, meaningful sharp change (not moving/blurred), or periodic keepalive. */
    bool should_tx = just_settled || (next != EDGE_MOVING && mad >= 1.5f && sharp >= EDGE_MIN_SHARP) || (s_frames_since_tx >= 8);
    if (should_tx) {
        s_frames_since_tx = 0;
    } else {
        s_frames_since_tx++;
    }

    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_state = next;
    s_last_mad = mad;
    s_last_sharp = sharp;
    if (inc_settle) {
        s_settle_count++;
    }
    xSemaphoreGive(s_lock);

    out->state = next;
    out->mad = mad;
    out->sharpness = sharp;
    out->just_settled = just_settled;
    out->should_tx = should_tx;
#endif
}

void edge_gate_get_stats(edge_stats_t *out) {
    if (out == NULL) {
        return;
    }
    if (s_lock != NULL) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    out->state = s_state;
    out->last_mad = s_last_mad;
    out->last_sharpness = s_last_sharp;
    out->settle_count = s_settle_count;
    if (s_lock != NULL) {
        xSemaphoreGive(s_lock);
    }
}

const char *edge_state_name(edge_state_t st) {
    switch (st) {
        case EDGE_MOVING:  return "MOVING";
        case EDGE_SETTLED: return "SETTLED";
        case EDGE_IDLE:
        default:           return "IDLE";
    }
}
