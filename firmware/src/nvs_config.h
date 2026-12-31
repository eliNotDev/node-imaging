#pragma once

#include <stdint.h>
#include "esp_err.h"

typedef struct {
    uint8_t node_id;
    char    wifi_ssid[33];
    char    wifi_pass[65];
    char    host_ip[16];
} node_runtime_cfg_t;

esp_err_t nvs_config_load(void);
void      nvs_config_get(node_runtime_cfg_t *out);

esp_err_t nvs_config_set_node_id(uint8_t node_id);
esp_err_t nvs_config_set_wifi(const char *ssid, const char *pass);
esp_err_t nvs_config_set_host_ip(const char *host_ip);
