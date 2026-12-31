#include "ble_prov.h"
#include "board_freenove_s3.h"
#include "camera_ctrl.h"
#include "config_loader.h"
#include "edge_gate.h"
#include "hw_periph.h"
#include "net_stream.h"
#include "nvs_config.h"
#include "ota_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs_flash.h"

static const char *TAG = "main";

static volatile uint8_t s_node_id = NODE_ID;
static QueueHandle_t    s_capture_queue;

static void init_status_led(void) {
    gpio_config_t io = {
        .pin_bit_mask = (1ULL << STATUS_LED_GPIO),
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    gpio_config(&io);
    gpio_set_level(STATUS_LED_GPIO, 0);
}

static void beacon_refresh_task(void *arg) {
    for (;;) {
        net_status_t st;
        net_stream_get_status(&st);
        float temp_c = hw_read_temp_c();
        int batt_mv = 0, batt_pct = -1;
        hw_read_battery(&batt_mv, &batt_pct);
        ble_prov_update_beacon(s_node_id, st.ip, st.rssi, temp_c, batt_pct);
        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}

static void serial_cli_task(void *arg) {
    char line[128];
    size_t pos = 0;

    for (;;) {
        int ch = fgetc(stdin);
        if (ch == EOF) {
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }
        if (ch == '\r') {
            continue;
        }
        if (ch != '\n') {
            if (pos + 1 < sizeof(line)) {
                line[pos++] = (char)ch;
            }
            continue;
        }
        line[pos] = '\0';
        pos = 0;
        if (line[0] == '\0') {
            continue;
        }

        if (strcmp(line, "show") == 0) {
            node_runtime_cfg_t c;
            nvs_config_get(&c);
            net_status_t st;
            net_stream_get_status(&st);
            int mv = 0, pct = -1;
            hw_read_battery(&mv, &pct);
            printf("CFG node_id=%u ssid='%s' host_ip='%s' ip=%s rssi=%d temp=%.1fC batt=%dmV(%d%%) tsf=%d espnow=%lu/%lu exp_lock=%d\n",
                   (unsigned)c.node_id, c.wifi_ssid, c.host_ip, st.ip, st.rssi,
                   (double)hw_read_temp_c(), mv, pct, st.tsf_active ? 1 : 0,
                   (unsigned long)st.espnow_tx, (unsigned long)st.espnow_rx,
                   camera_ctrl_is_exposure_locked() ? 1 : 0);
        } else if (strncmp(line, "set node_id ", 12) == 0) {
            int nid = atoi(line + 12);
            if (nid >= 0 && nid <= 4 && nvs_config_set_node_id((uint8_t)nid) == ESP_OK) {
                s_node_id = (uint8_t)nid;
                net_stream_set_node_id((uint8_t)nid);
                hw_periph_set_node_id((uint8_t)nid);
                printf("OK node_id=%d (reboot to apply fully)\n", nid);
            } else {
                printf("ERR node_id must be 0..4\n");
            }
        } else if (strncmp(line, "set ssid ", 9) == 0) {
            if (nvs_config_set_wifi(line + 9, NULL) == ESP_OK) {
                printf("OK ssid updated (reboot to connect)\n");
            } else {
                printf("ERR failed saving ssid\n");
            }
        } else if (strncmp(line, "set pass ", 9) == 0) {
            if (nvs_config_set_wifi(NULL, line + 9) == ESP_OK) {
                printf("OK pass updated (reboot to connect)\n");
            } else {
                printf("ERR failed saving pass\n");
            }
        } else if (strncmp(line, "set host_ip ", 12) == 0) {
            if (nvs_config_set_host_ip(line + 12) == ESP_OK) {
                printf("OK host_ip updated (reboot to apply)\n");
            } else {
                printf("ERR failed saving host_ip\n");
            }
        } else if (strcmp(line, "reboot") == 0) {
            printf("Rebooting...\n");
            fflush(stdout);
            vTaskDelay(pdMS_TO_TICKS(150));
            esp_restart();
        } else {
            printf("Commands: show | set node_id <0..4> | set ssid <val> | set pass <val> | set host_ip <val> | reboot\n");
        }
        fflush(stdout);
    }
}

static void camera_tx_task(void *arg) {
    uint16_t frame_id = 0;
    const TickType_t free_period = pdMS_TO_TICKS(FREE_FPS > 0 ? (1000 / FREE_FPS) : 250);
    bool was_connected = false;

    for (;;) {
        if (!net_stream_is_connected()) {
            was_connected = false;
            hw_led_set_state(HW_LED_CONNECTING);
            gpio_set_level(STATUS_LED_GPIO, 1);
            vTaskDelay(pdMS_TO_TICKS(150));
            gpio_set_level(STATUS_LED_GPIO, 0);
            vTaskDelay(pdMS_TO_TICKS(150));
            continue;
        }
        if (!was_connected) {
            was_connected = true;
            hw_led_set_state(HW_LED_IDLE);
        }

        if (net_stream_get_mode() == NODE_MODE_FREE) {
            TickType_t t0 = xTaskGetTickCount();
            camera_fb_t *fb = camera_ctrl_capture();
            if (fb != NULL) {
                /* Stamp true Wi-Fi TSF microsecond hardware shutter time */
                bool is_tsf = false;
                uint64_t ts_us = net_stream_get_hw_ts_us(&is_tsf);
                edge_result_t er;
                edge_gate_analyze(fb->buf, fb->len, &er);

                if (er.state == EDGE_MOVING) {
                    hw_led_set_state(HW_LED_MOVING);
                } else if (er.just_settled) {
                    hw_led_set_state(HW_LED_SETTLED);
                }

                if (er.should_tx) {
                    gpio_set_level(STATUS_LED_GPIO, 1);
                    net_stream_send_jpeg(frame_id++, fb->buf, fb->len, ts_us);
                    gpio_set_level(STATUS_LED_GPIO, 0);
                }
                camera_ctrl_return(fb);
                if (er.state == EDGE_IDLE) {
                    hw_led_set_state(HW_LED_IDLE);
                }
            }
            TickType_t elapsed = xTaskGetTickCount() - t0;
            if (elapsed < free_period) {
                vTaskDelay(free_period - elapsed);
            }
            continue;
        }

        capture_req_t req;
        if (xQueueReceive(s_capture_queue, &req, pdMS_TO_TICKS(200)) == pdTRUE) {
            if (req.has_host_ip) {
                net_stream_set_host_ip_be(req.host_ip_be);
            }
            camera_fb_t *fb = camera_ctrl_capture();
            if (fb != NULL) {
                /* Stamp true Wi-Fi TSF microsecond shutter time (fallback: esp_timer | WIRE_TS_LOCAL_FLAG) */
                bool is_tsf = false;
                uint64_t ts_us = net_stream_get_hw_ts_us(&is_tsf);

                if (STAGGER_MS > 0 && s_node_id > 0) {
                    vTaskDelay(pdMS_TO_TICKS((uint32_t)s_node_id * (uint32_t)STAGGER_MS));
                }
                hw_led_set_state(HW_LED_CAPTURE_FLASH);
                gpio_set_level(STATUS_LED_GPIO, 1);
                net_stream_send_jpeg(frame_id++, fb->buf, fb->len, ts_us);
                gpio_set_level(STATUS_LED_GPIO, 0);

                /* Run edge analysis AFTER transmitting so Node 0 never delays into Node 1's stagger slot. */
                edge_result_t er;
                edge_gate_analyze(fb->buf, fb->len, &er);
                camera_ctrl_return(fb);

                if (er.state == EDGE_MOVING) {
                    hw_led_set_state(HW_LED_MOVING);
                } else if (er.just_settled) {
                    hw_led_set_state(HW_LED_SETTLED);
                } else {
                    hw_led_set_state(HW_LED_IDLE);
                }
            } else {
                hw_led_set_state(HW_LED_ERROR);
                ESP_LOGW(TAG, "camera_ctrl_capture returned NULL");
            }
        }
    }
}

void app_main(void) {
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    init_status_led();
    ESP_ERROR_CHECK(nvs_config_load());

    node_runtime_cfg_t cfg;
    nvs_config_get(&cfg);
    s_node_id = cfg.node_id;
    ESP_LOGI(TAG, "Booting ESP32-S3 DA3 Node %u (FW %s)", (unsigned)s_node_id, FW_VERSION);

    hw_periph_init(s_node_id);
    edge_gate_init();

    s_capture_queue = xQueueCreate(1, sizeof(capture_req_t));
    if (s_capture_queue == NULL) {
        ESP_LOGE(TAG, "Failed creating capture queue");
        return;
    }

    if (camera_ctrl_init() != ESP_OK) {
        hw_led_set_state(HW_LED_ERROR);
        ESP_LOGE(TAG, "Camera initialization failed");
    }

    ESP_ERROR_CHECK(net_stream_init(s_node_id, s_capture_queue));
    ble_prov_start(s_node_id);
    ESP_ERROR_CHECK(ota_server_start());

    xTaskCreatePinnedToCore(camera_tx_task, "cam_tx", 8192, NULL, 5, NULL, 1);
    xTaskCreate(beacon_refresh_task, "ble_beacon", 3072, NULL, 2, NULL);
    xTaskCreate(serial_cli_task, "serial_cli", 3072, NULL, 1, NULL);
}
