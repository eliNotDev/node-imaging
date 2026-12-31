#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

esp_err_t ble_prov_start(uint8_t node_id);
bool      ble_prov_is_active(void);
void      ble_prov_update_beacon(
    uint8_t node_id,
    const char *ip_str,
    int rssi,
    float temp_c,
    int batt_pct
);
