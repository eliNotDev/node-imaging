#pragma once

#include <stdint.h>
#include "esp_err.h"

typedef enum {
    HW_LED_CONNECTING = 0,
    HW_LED_IDLE,
    HW_LED_CAPTURE_FLASH,
    HW_LED_MOVING,
    HW_LED_SETTLED,
    HW_LED_ERROR,
} hw_led_state_t;

esp_err_t hw_periph_init(uint8_t node_id);
void      hw_periph_set_node_id(uint8_t node_id);
void      hw_led_set_state(hw_led_state_t state);
float     hw_read_temp_c(void);
void      hw_read_battery(int *out_mv, int *out_pct);
