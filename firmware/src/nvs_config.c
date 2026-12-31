#include "nvs_config.h"
#include "config_loader.h"

#include <stdio.h>
#include <string.h>

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "nvs.h"
#include "nvs_flash.h"

static const char *TAG = "nvs_config";
static const char *NVS_NS = "node_cfg";

static SemaphoreHandle_t  s_lock = NULL;
static node_runtime_cfg_t s_cfg;

static void ensure_lock(void) {
    if (s_lock == NULL) {
        s_lock = xSemaphoreCreateMutex();
    }
}

static void load_str_or_default(nvs_handle_t h, const char *key, char *dst, size_t dst_sz, const char *fallback) {
    size_t len = dst_sz;
    if (nvs_get_str(h, key, dst, &len) == ESP_OK && dst[0] != '\0') {
        dst[dst_sz - 1] = '\0';
        return;
    }
    snprintf(dst, dst_sz, "%s", fallback != NULL ? fallback : "");
}

esp_err_t nvs_config_load(void) {
    ensure_lock();
    if (s_lock == NULL) {
        return ESP_ERR_NO_MEM;
    }

    xSemaphoreTake(s_lock, portMAX_DELAY);
    memset(&s_cfg, 0, sizeof(s_cfg));
    s_cfg.node_id = (uint8_t)NODE_ID;
    snprintf(s_cfg.wifi_ssid, sizeof(s_cfg.wifi_ssid), "%s", WIFI_SSID);
    snprintf(s_cfg.wifi_pass, sizeof(s_cfg.wifi_pass), "%s", WIFI_PASS);
    snprintf(s_cfg.host_ip, sizeof(s_cfg.host_ip), "%s", HOST_IP);

    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err == ESP_OK) {
#ifdef NODE_ID_EXPLICIT
        s_cfg.node_id = (uint8_t)NODE_ID;
        nvs_set_u8(h, "node_id", s_cfg.node_id);
        nvs_commit(h);
        ESP_LOGI(TAG, "Saved explicit node_id=%u into NVS", s_cfg.node_id);
#else
        uint8_t stored = 0;
        if (nvs_get_u8(h, "node_id", &stored) == ESP_OK) {
            s_cfg.node_id = stored;
        } else {
            nvs_set_u8(h, "node_id", s_cfg.node_id);
            nvs_commit(h);
        }
#endif
        load_str_or_default(h, "wifi_ssid", s_cfg.wifi_ssid, sizeof(s_cfg.wifi_ssid), WIFI_SSID);
        load_str_or_default(h, "wifi_pass", s_cfg.wifi_pass, sizeof(s_cfg.wifi_pass), WIFI_PASS);
        load_str_or_default(h, "host_ip", s_cfg.host_ip, sizeof(s_cfg.host_ip), HOST_IP);
        nvs_close(h);
    } else {
        ESP_LOGW(TAG, "nvs_open failed (%s); using compile-time defaults", esp_err_to_name(err));
    }

    ESP_LOGI(TAG, "Active config: node_id=%u ssid='%s' host_ip='%s'",
             (unsigned)s_cfg.node_id, s_cfg.wifi_ssid, s_cfg.host_ip);
    xSemaphoreGive(s_lock);
    return ESP_OK;
}

void nvs_config_get(node_runtime_cfg_t *out) {
    if (out == NULL) {
        return;
    }
    ensure_lock();
    xSemaphoreTake(s_lock, portMAX_DELAY);
    *out = s_cfg;
    xSemaphoreGive(s_lock);
}

esp_err_t nvs_config_set_node_id(uint8_t node_id) {
    if (node_id > 4) {
        return ESP_ERR_INVALID_ARG;
    }
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) {
        return err;
    }
    err = nvs_set_u8(h, "node_id", node_id);
    if (err == ESP_OK) {
        err = nvs_commit(h);
    }
    nvs_close(h);
    if (err == ESP_OK) {
        ensure_lock();
        xSemaphoreTake(s_lock, portMAX_DELAY);
        s_cfg.node_id = node_id;
        xSemaphoreGive(s_lock);
        ESP_LOGI(TAG, "Updated NVS node_id=%u", (unsigned)node_id);
    }
    return err;
}

esp_err_t nvs_config_set_wifi(const char *ssid, const char *pass) {
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) {
        return err;
    }
    if (ssid != NULL) {
        err = nvs_set_str(h, "wifi_ssid", ssid);
    }
    if (err == ESP_OK && pass != NULL) {
        err = nvs_set_str(h, "wifi_pass", pass);
    }
    if (err == ESP_OK) {
        err = nvs_commit(h);
    }
    nvs_close(h);
    if (err == ESP_OK) {
        ensure_lock();
        xSemaphoreTake(s_lock, portMAX_DELAY);
        if (ssid != NULL) {
            snprintf(s_cfg.wifi_ssid, sizeof(s_cfg.wifi_ssid), "%s", ssid);
        }
        if (pass != NULL) {
            snprintf(s_cfg.wifi_pass, sizeof(s_cfg.wifi_pass), "%s", pass);
        }
        xSemaphoreGive(s_lock);
        ESP_LOGI(TAG, "Updated NVS Wi-Fi credentials (ssid='%s')", s_cfg.wifi_ssid);
    }
    return err;
}

esp_err_t nvs_config_set_host_ip(const char *host_ip) {
    const char *val = host_ip != NULL ? host_ip : "";
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) {
        return err;
    }
    err = nvs_set_str(h, "host_ip", val);
    if (err == ESP_OK) {
        err = nvs_commit(h);
    }
    nvs_close(h);
    if (err == ESP_OK) {
        ensure_lock();
        xSemaphoreTake(s_lock, portMAX_DELAY);
        snprintf(s_cfg.host_ip, sizeof(s_cfg.host_ip), "%s", val);
        xSemaphoreGive(s_lock);
        ESP_LOGI(TAG, "Updated NVS host_ip='%s'", s_cfg.host_ip);
    }
    return err;
}
