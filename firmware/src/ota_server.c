#include "ota_server.h"
#include "ble_prov.h"
#include "camera_ctrl.h"
#include "config_loader.h"
#include "edge_gate.h"
#include "hw_periph.h"
#include "net_stream.h"
#include "nvs_config.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_ota_ops.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "ota_server";

static void reboot_task(void *arg) {
    vTaskDelay(pdMS_TO_TICKS(600));
    esp_restart();
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void url_decode_inplace(char *s) {
    char *r = s;
    char *w = s;
    while (*r != '\0') {
        if (*r == '+') {
            *w++ = ' ';
            r++;
        } else if (*r == '%' && r[1] != '\0' && r[2] != '\0') {
            int hi = hex_val(r[1]);
            int lo = hex_val(r[2]);
            if (hi >= 0 && lo >= 0) {
                *w++ = (char)((hi << 4) | lo);
                r += 3;
            } else {
                *w++ = *r++;
            }
        } else {
            *w++ = *r++;
        }
    }
    *w = '\0';
}

static bool check_auth_token(httpd_req_t *req) {
    if (OTA_AUTH_TOKEN[0] == '\0') {
        return true;
    }
    char hdr[96];
    if (httpd_req_get_hdr_value_str(req, "X-Auth-Token", hdr, sizeof(hdr)) != ESP_OK) {
        return false;
    }
    return strcmp(hdr, OTA_AUTH_TOKEN) == 0;
}

static esp_err_t status_get_handler(httpd_req_t *req) {
    net_status_t st;
    net_stream_get_status(&st);

    edge_stats_t es;
    edge_gate_get_stats(&es);

    float temp_c = hw_read_temp_c();
    int batt_mv = 0, batt_pct = -1;
    hw_read_battery(&batt_mv, &batt_pct);

    uint32_t free_heap = (uint32_t)esp_get_free_heap_size();
    uint32_t free_psram = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

    char body[640];
    int n = snprintf(
        body,
        sizeof(body),
        "{\"node_id\":%u,\"ip\":\"%s\",\"rssi\":%d,"
        "\"free_heap\":%lu,\"free_psram\":%lu,"
        "\"frames_tx\":%lu,\"tx_retries\":%lu,\"tx_drops\":%lu,"
        "\"mode\":\"%s\",\"exposure_locked\":%s,\"host_ip\":\"%s\","
        "\"temp_c\":%.1f,\"batt_mv\":%d,\"batt_pct\":%d,"
        "\"tsf_active\":%s,\"espnow_tx\":%lu,\"espnow_rx\":%lu,"
        "\"edge_state\":\"%s\",\"edge_mad\":%.1f,\"edge_sharp\":%.1f,\"edge_settles\":%lu,"
        "\"ble_active\":%s,\"fw_version\":\"%s\"}\n",
        (unsigned)st.node_id,
        st.ip,
        st.rssi,
        (unsigned long)free_heap,
        (unsigned long)free_psram,
        (unsigned long)st.frames_tx,
        (unsigned long)st.tx_retries,
        (unsigned long)st.tx_drops,
        st.mode == NODE_MODE_FREE ? "free" : "triggered",
        camera_ctrl_is_exposure_locked() ? "true" : "false",
        st.host_ip,
        (double)temp_c,
        batt_mv,
        batt_pct,
        st.tsf_active ? "true" : "false",
        (unsigned long)st.espnow_tx,
        (unsigned long)st.espnow_rx,
        edge_state_name(es.state),
        (double)es.last_mad,
        (double)es.last_sharpness,
        (unsigned long)es.settle_count,
        ble_prov_is_active() ? "true" : "false",
        FW_VERSION
    );

    if (n < 0) {
        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_sendstr(req, "{\"error\":\"format failed\"}\n");
    }
    size_t send_len = ((size_t)n >= sizeof(body)) ? (sizeof(body) - 1) : (size_t)n;
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_send(req, body, (ssize_t)send_len);
}

static esp_err_t mode_post_handler(httpd_req_t *req) {
    char query[64];
    char val[24];
    if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK &&
        httpd_query_key_value(query, "v", val, sizeof(val)) == ESP_OK) {
        if (strcmp(val, "free") == 0) {
            net_stream_set_mode(NODE_MODE_FREE);
            return httpd_resp_sendstr(req, "{\"mode\":\"free\"}\n");
        }
        if (strcmp(val, "triggered") == 0) {
            net_stream_set_mode(NODE_MODE_TRIGGERED);
            return httpd_resp_sendstr(req, "{\"mode\":\"triggered\"}\n");
        }
    }
    httpd_resp_set_status(req, "400 Bad Request");
    return httpd_resp_sendstr(req, "{\"error\":\"use ?v=triggered|free\"}\n");
}

static esp_err_t exposure_post_handler(httpd_req_t *req) {
    char query[64];
    char val[16];
    if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK &&
        httpd_query_key_value(query, "lock", val, sizeof(val)) == ESP_OK) {
        bool locked = (strcmp(val, "1") == 0 || strcmp(val, "true") == 0);
        camera_ctrl_set_exposure_lock(locked);
        return httpd_resp_sendstr(req, locked ? "{\"exposure_locked\":true}\n" : "{\"exposure_locked\":false}\n");
    }
    httpd_resp_set_status(req, "400 Bad Request");
    return httpd_resp_sendstr(req, "{\"error\":\"use ?lock=1|0\"}\n");
}

static esp_err_t config_post_handler(httpd_req_t *req) {
    if (!check_auth_token(req)) {
        httpd_resp_set_status(req, "401 Unauthorized");
        return httpd_resp_sendstr(req, "{\"error\":\"unauthorized\"}\n");
    }
    char query[256];
    char val[80];
    bool updated = false;
    bool do_reboot = false;

    if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) {
        httpd_resp_set_status(req, "400 Bad Request");
        return httpd_resp_sendstr(req, "{\"error\":\"provide query params node_id/ssid/pass/host_ip\"}\n");
    }

    if (httpd_query_key_value(query, "node_id", val, sizeof(val)) == ESP_OK) {
        url_decode_inplace(val);
        int nid = atoi(val);
        if (nid < 0 || nid > 4) {
            httpd_resp_set_status(req, "400 Bad Request");
            return httpd_resp_sendstr(req, "{\"error\":\"node_id must be 0..4\"}\n");
        }
        if (nvs_config_set_node_id((uint8_t)nid) != ESP_OK) {
            httpd_resp_set_status(req, "500 Internal Server Error");
            return httpd_resp_sendstr(req, "{\"error\":\"failed saving node_id\"}\n");
        }
        updated = true;
    }

    char ssid_buf[97] = {0};
    char pass_buf[193] = {0};
    bool has_ssid = (httpd_query_key_value(query, "ssid", ssid_buf, sizeof(ssid_buf)) == ESP_OK);
    bool has_pass = (httpd_query_key_value(query, "pass", pass_buf, sizeof(pass_buf)) == ESP_OK);
    if (has_ssid) {
        url_decode_inplace(ssid_buf);
        ssid_buf[32] = '\0';
    }
    if (has_pass) {
        url_decode_inplace(pass_buf);
        pass_buf[64] = '\0';
    }
    if (has_ssid || has_pass) {
        if (nvs_config_set_wifi(has_ssid ? ssid_buf : NULL, has_pass ? pass_buf : NULL) != ESP_OK) {
            httpd_resp_set_status(req, "500 Internal Server Error");
            return httpd_resp_sendstr(req, "{\"error\":\"failed saving wifi\"}\n");
        }
        updated = true;
    }

    if (httpd_query_key_value(query, "host_ip", val, sizeof(val)) == ESP_OK) {
        url_decode_inplace(val);
        if (nvs_config_set_host_ip(val) != ESP_OK) {
            httpd_resp_set_status(req, "500 Internal Server Error");
            return httpd_resp_sendstr(req, "{\"error\":\"failed saving host_ip\"}\n");
        }
        updated = true;
    }

    if (httpd_query_key_value(query, "reboot", val, sizeof(val)) == ESP_OK) {
        do_reboot = (strcmp(val, "1") == 0 || strcmp(val, "true") == 0);
    }

    if (!updated) {
        httpd_resp_set_status(req, "400 Bad Request");
        return httpd_resp_sendstr(req, "{\"error\":\"no recognized config params\"}\n");
    }

    httpd_resp_set_type(req, "application/json");
    esp_err_t res = httpd_resp_sendstr(req, do_reboot ? "{\"ok\":true,\"rebooting\":true}\n" : "{\"ok\":true}\n");
    if (do_reboot) {
        xTaskCreate(reboot_task, "cfg_reboot", 2048, NULL, 5, NULL);
    }
    return res;
}

static esp_err_t ota_post_handler(httpd_req_t *req) {
    if (!check_auth_token(req)) {
        httpd_resp_set_status(req, "401 Unauthorized");
        return httpd_resp_sendstr(req, "Unauthorized\n");
    }
    if (req->content_len <= 0) {
        httpd_resp_set_status(req, "400 Bad Request");
        return httpd_resp_sendstr(req, "Missing Content-Length or empty OTA image\n");
    }
    const esp_partition_t *update_part = esp_ota_get_next_update_partition(NULL);
    if (update_part == NULL) {
        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_sendstr(req, "No OTA partition available\n");
    }

    ESP_LOGI(TAG, "Starting OTA (%d bytes) -> partition '%s' @ 0x%lx",
             req->content_len, update_part->label, (unsigned long)update_part->address);

    uint8_t *buf = (uint8_t *)malloc(2048);
    if (buf == NULL) {
        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_sendstr(req, "Out of memory\n");
    }

    esp_ota_handle_t ota_handle = 0;
    esp_err_t err = esp_ota_begin(update_part, OTA_WITH_SEQUENTIAL_WRITES, &ota_handle);
    if (err != ESP_OK) {
        free(buf);
        ESP_LOGE(TAG, "esp_ota_begin failed: %s", esp_err_to_name(err));
        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_sendstr(req, "esp_ota_begin failed\n");
    }

    int remaining = req->content_len;
    while (remaining > 0) {
        int to_read = remaining < 2048 ? remaining : 2048;
        int r = httpd_req_recv(req, (char *)buf, to_read);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) {
            continue;
        }
        if (r <= 0) {
            free(buf);
            ESP_LOGE(TAG, "OTA recv failed: %d", r);
            esp_ota_abort(ota_handle);
            httpd_resp_set_status(req, "500 Internal Server Error");
            return httpd_resp_sendstr(req, "OTA upload interrupted\n");
        }
        err = esp_ota_write(ota_handle, buf, (size_t)r);
        if (err != ESP_OK) {
            free(buf);
            ESP_LOGE(TAG, "esp_ota_write failed: %s", esp_err_to_name(err));
            esp_ota_abort(ota_handle);
            httpd_resp_set_status(req, "500 Internal Server Error");
            return httpd_resp_sendstr(req, "esp_ota_write failed\n");
        }
        remaining -= r;
    }
    free(buf);

    err = esp_ota_end(ota_handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_ota_end failed: %s", esp_err_to_name(err));
        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_sendstr(req, "esp_ota_end failed\n");
    }

    err = esp_ota_set_boot_partition(update_part);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_ota_set_boot_partition failed: %s", esp_err_to_name(err));
        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_sendstr(req, "esp_ota_set_boot_partition failed\n");
    }

    ESP_LOGI(TAG, "OTA complete; rebooting...");
    httpd_resp_sendstr(req, "OTA OK, rebooting\n");
    xTaskCreate(reboot_task, "ota_reboot", 2048, NULL, 5, NULL);
    return ESP_OK;
}

esp_err_t ota_server_start(void) {
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.server_port = OTA_PORT;
    cfg.stack_size = 8192;
    cfg.recv_wait_timeout = 15;
    cfg.send_wait_timeout = 10;

    httpd_handle_t server = NULL;
    esp_err_t err = httpd_start(&server, &cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "httpd_start failed: %s", esp_err_to_name(err));
        return err;
    }

    static const httpd_uri_t uri_status = {
        .uri = "/status",
        .method = HTTP_GET,
        .handler = status_get_handler,
    };
    static const httpd_uri_t uri_mode = {
        .uri = "/mode",
        .method = HTTP_POST,
        .handler = mode_post_handler,
    };
    static const httpd_uri_t uri_exposure = {
        .uri = "/exposure",
        .method = HTTP_POST,
        .handler = exposure_post_handler,
    };
    static const httpd_uri_t uri_config = {
        .uri = "/config",
        .method = HTTP_POST,
        .handler = config_post_handler,
    };
    static const httpd_uri_t uri_ota = {
        .uri = "/ota",
        .method = HTTP_POST,
        .handler = ota_post_handler,
    };

    httpd_register_uri_handler(server, &uri_status);
    httpd_register_uri_handler(server, &uri_mode);
    httpd_register_uri_handler(server, &uri_exposure);
    httpd_register_uri_handler(server, &uri_config);
    httpd_register_uri_handler(server, &uri_ota);

    ESP_LOGI(TAG, "HTTP status/control/OTA server listening on :%d", OTA_PORT);
    return ESP_OK;
}
