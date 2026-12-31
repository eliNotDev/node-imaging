#include "hw_periph.h"
#include "board_freenove_s3.h"
#include "config_loader.h"

#include <string.h>

#include "driver/rmt_encoder.h"
#include "driver/rmt_tx.h"
#include "driver/temperature_sensor.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

static const char *TAG = "hw_periph";

/* Dashboard palette: cyan, purple, green, amber, rose */
static const uint8_t s_node_rgb[5][3] = {
    { 56, 189, 248}, /* Node 0 */
    {167, 139, 250}, /* Node 1 */
    { 52, 211, 153}, /* Node 2 */
    {251, 191,  36}, /* Node 3 */
    {251, 113, 133}, /* Node 4 */
};

static volatile uint8_t           s_node_id = 0;
static SemaphoreHandle_t          s_hw_lock = NULL;
static rmt_channel_handle_t       s_led_chan = NULL;
static rmt_encoder_handle_t       s_led_enc = NULL;
static temperature_sensor_handle_t s_tsens = NULL;
static adc_oneshot_unit_handle_t  s_adc = NULL;
static adc_cali_handle_t          s_adc_cali = NULL;

static void ws2812_write_rgb(uint8_t r, uint8_t g, uint8_t b) {
    if (s_led_chan == NULL || s_led_enc == NULL) {
        return;
    }
    /* WS2812 expects GRB byte order */
    uint8_t grb[3] = {g, r, b};
    rmt_transmit_config_t tx_cfg = {
        .loop_count = 0,
    };
    if (rmt_transmit(s_led_chan, s_led_enc, grb, sizeof(grb), &tx_cfg) == ESP_OK) {
        rmt_tx_wait_all_done(s_led_chan, 20);
    }
}

static void init_ws2812(void) {
    rmt_tx_channel_config_t chan_cfg = {
        .gpio_num = RGB_LED_GPIO,
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = 10000000, /* 10 MHz -> 0.1 us / tick */
        .mem_block_symbols = 64,
        .trans_queue_depth = 2,
    };
    esp_err_t err = rmt_new_tx_channel(&chan_cfg, &s_led_chan);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "WS2812 RMT channel init failed: %s", esp_err_to_name(err));
        s_led_chan = NULL;
        return;
    }

    rmt_bytes_encoder_config_t enc_cfg = {
        .bit0 = {
            .level0 = 1, .duration0 = 4, /* 0.4 us high */
            .level1 = 0, .duration1 = 8, /* 0.8 us low */
        },
        .bit1 = {
            .level0 = 1, .duration0 = 8, /* 0.8 us high */
            .level1 = 0, .duration1 = 4, /* 0.4 us low */
        },
        .flags.msb_first = 1,
    };
    err = rmt_new_bytes_encoder(&enc_cfg, &s_led_enc);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "WS2812 encoder init failed: %s", esp_err_to_name(err));
        s_led_enc = NULL;
        return;
    }
    ESP_ERROR_CHECK(rmt_enable(s_led_chan));
    ESP_LOGI(TAG, "WS2812 RGB LED ready on GPIO %d", RGB_LED_GPIO);
}

static void init_temp_sensor(void) {
    temperature_sensor_config_t cfg = TEMPERATURE_SENSOR_CONFIG_DEFAULT(10, 80);
    if (temperature_sensor_install(&cfg, &s_tsens) == ESP_OK) {
        if (temperature_sensor_enable(s_tsens) == ESP_OK) {
            ESP_LOGI(TAG, "Internal temperature sensor enabled");
            return;
        }
    }
    ESP_LOGW(TAG, "Internal temperature sensor unavailable");
    s_tsens = NULL;
}

static void init_batt_adc(void) {
    adc_oneshot_unit_init_cfg_t unit_cfg = {
        .unit_id = ADC_UNIT_1,
    };
    if (adc_oneshot_new_unit(&unit_cfg, &s_adc) != ESP_OK) {
        s_adc = NULL;
        return;
    }
    adc_oneshot_chan_cfg_t chan_cfg = {
        .atten = ADC_ATTEN_DB_12,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    if (adc_oneshot_config_channel(s_adc, BATT_ADC_CHANNEL, &chan_cfg) != ESP_OK) {
        s_adc = NULL;
        return;
    }
#if ADC_CALI_SCHEME_CURVE_FITTING_SUPPORTED
    adc_cali_curve_fitting_config_t cali_cfg = {
        .unit_id = ADC_UNIT_1,
        .chan = BATT_ADC_CHANNEL,
        .atten = ADC_ATTEN_DB_12,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    if (adc_cali_create_scheme_curve_fitting(&cali_cfg, &s_adc_cali) != ESP_OK) {
        s_adc_cali = NULL;
    }
#endif
    ESP_LOGI(TAG, "Battery ADC ready on ADC1_CH%d (ratio=%.2f)", (int)BATT_ADC_CHANNEL, (double)BATT_DIVIDER_RATIO);
}

esp_err_t hw_periph_init(uint8_t node_id) {
    s_hw_lock = xSemaphoreCreateMutex();
    if (s_hw_lock == NULL) {
        return ESP_ERR_NO_MEM;
    }
    s_node_id = node_id;
    init_ws2812();
    init_temp_sensor();
    init_batt_adc();
    hw_led_set_state(HW_LED_CONNECTING);
    return ESP_OK;
}

void hw_periph_set_node_id(uint8_t node_id) {
    s_node_id = node_id;
}

void hw_led_set_state(hw_led_state_t state) {
    uint8_t idx = s_node_id % 5;
    uint8_t br = (uint8_t)RGB_LED_BRIGHTNESS;
    if (s_hw_lock != NULL) {
        xSemaphoreTake(s_hw_lock, portMAX_DELAY);
    }
    switch (state) {
        case HW_LED_IDLE:
            ws2812_write_rgb(
                (uint8_t)((s_node_rgb[idx][0] * br) / 255),
                (uint8_t)((s_node_rgb[idx][1] * br) / 255),
                (uint8_t)((s_node_rgb[idx][2] * br) / 255)
            );
            break;
        case HW_LED_CONNECTING:
            ws2812_write_rgb((uint8_t)(br / 2), (uint8_t)(br / 2), 0);
            break;
        case HW_LED_CAPTURE_FLASH:
            ws2812_write_rgb((uint8_t)(br + 40 > 255 ? 255 : br + 40),
                             (uint8_t)(br + 40 > 255 ? 255 : br + 40),
                             (uint8_t)(br + 40 > 255 ? 255 : br + 40));
            break;
        case HW_LED_MOVING:
            ws2812_write_rgb(br, (uint8_t)(br / 3), 0);
            break;
        case HW_LED_SETTLED:
            ws2812_write_rgb(0, br, (uint8_t)(br / 3));
            break;
        case HW_LED_ERROR:
        default:
            ws2812_write_rgb(br, 0, 0);
            break;
    }
    if (s_hw_lock != NULL) {
        xSemaphoreGive(s_hw_lock);
    }
}

float hw_read_temp_c(void) {
    if (s_tsens == NULL) {
        return -999.0f;
    }
    float t = -999.0f;
    if (s_hw_lock != NULL) {
        xSemaphoreTake(s_hw_lock, portMAX_DELAY);
    }
    esp_err_t err = temperature_sensor_get_celsius(s_tsens, &t);
    if (s_hw_lock != NULL) {
        xSemaphoreGive(s_hw_lock);
    }
    return err == ESP_OK ? t : -999.0f;
}

void hw_read_battery(int *out_mv, int *out_pct) {
    if (out_mv != NULL) *out_mv = 0;
    if (out_pct != NULL) *out_pct = -1;
    if (s_adc == NULL) {
        return;
    }
    int sum = 0;
    int valid = 0;
    if (s_hw_lock != NULL) {
        xSemaphoreTake(s_hw_lock, portMAX_DELAY);
    }
    for (int i = 0; i < 8; ++i) {
        int raw = 0;
        if (adc_oneshot_read(s_adc, BATT_ADC_CHANNEL, &raw) == ESP_OK) {
            sum += raw;
            valid++;
        }
    }
    if (valid == 0) {
        if (s_hw_lock != NULL) {
            xSemaphoreGive(s_hw_lock);
        }
        return;
    }
    int avg_raw = sum / valid;
    int pin_mv = 0;
    if (s_adc_cali != NULL && adc_cali_raw_to_voltage(s_adc_cali, avg_raw, &pin_mv) == ESP_OK) {
        /* calibrated */
    } else {
        pin_mv = (avg_raw * 3100) / 4095;
    }
    if (s_hw_lock != NULL) {
        xSemaphoreGive(s_hw_lock);
    }
    int batt_mv = (int)((float)pin_mv * (float)BATT_DIVIDER_RATIO);
    /* Treat floating/USB-only pins (< 2000 mV) as unattached battery */
    if (batt_mv < 2000) {
        return;
    }
    int pct = ((batt_mv - 3300) * 100) / (4200 - 3300);
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    if (out_mv != NULL) *out_mv = batt_mv;
    if (out_pct != NULL) *out_pct = pct;
}
