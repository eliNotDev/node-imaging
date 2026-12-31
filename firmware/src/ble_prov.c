#include "ble_prov.h"
#include "config_loader.h"
#include "nvs_config.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_log.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#if BLE_PROV_ENABLE
#include "host/ble_hs.h"
#include "host/util/util.h"
#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"
#include "services/gap/ble_svc_gap.h"
#include "services/gatt/ble_svc_gatt.h"
#endif

static const char *TAG = "ble_prov";
static volatile bool s_active = false;
static volatile bool s_connected = false;
static SemaphoreHandle_t s_ble_lock = NULL;

#if BLE_PROV_ENABLE

/* Custom 128-bit UUIDs for DA3 Node Provisioning Service */
static const ble_uuid128_t SVC_UUID = BLE_UUID128_INIT(
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0x01, 0x23, 0x45, 0x67, 0x00, 0x00, 0xda, 0x30
);
static const ble_uuid128_t CHR_NODE_ID_UUID = BLE_UUID128_INIT(
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0x01, 0x23, 0x45, 0x67, 0x01, 0x00, 0xda, 0x30
);
static const ble_uuid128_t CHR_SSID_UUID = BLE_UUID128_INIT(
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0x01, 0x23, 0x45, 0x67, 0x02, 0x00, 0xda, 0x30
);
static const ble_uuid128_t CHR_PASS_UUID = BLE_UUID128_INIT(
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0x01, 0x23, 0x45, 0x67, 0x03, 0x00, 0xda, 0x30
);
static const ble_uuid128_t CHR_HOST_IP_UUID = BLE_UUID128_INIT(
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0x01, 0x23, 0x45, 0x67, 0x04, 0x00, 0xda, 0x30
);
static const ble_uuid128_t CHR_REBOOT_UUID = BLE_UUID128_INIT(
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0x01, 0x23, 0x45, 0x67, 0x05, 0x00, 0xda, 0x30
);
static const ble_uuid128_t CHR_STATUS_UUID = BLE_UUID128_INIT(
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0x01, 0x23, 0x45, 0x67, 0x06, 0x00, 0xda, 0x30
);

static uint8_t s_own_addr_type = 0;
static uint8_t s_node_id = 0;
static uint8_t s_mfg_data[10] = {0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0xFF};
static char    s_status_str[96] = "booting";

static void ble_reboot_task(void *arg) {
    vTaskDelay(pdMS_TO_TICKS(500));
    esp_restart();
}

static int read_mbuf_str(struct os_mbuf *om, char *dst, size_t dst_sz) {
    uint16_t len = OS_MBUF_PKTLEN(om);
    if (len >= dst_sz) {
        len = (uint16_t)(dst_sz - 1);
    }
    int rc = ble_hs_mbuf_to_flat(om, dst, len, NULL);
    if (rc != 0) {
        return rc;
    }
    dst[len] = '\0';
    return 0;
}

static int gatt_access_cb(uint16_t conn_handle, uint16_t attr_handle,
                          struct ble_gatt_access_ctxt *ctxt, void *arg) {
    const ble_uuid_t *uuid = ctxt->chr->uuid;
    node_runtime_cfg_t cfg;
    nvs_config_get(&cfg);

    if (ble_uuid_cmp(uuid, &CHR_NODE_ID_UUID.u) == 0) {
        if (ctxt->op == BLE_GATT_ACCESS_OP_READ_CHR) {
            char buf[8];
            int n = snprintf(buf, sizeof(buf), "%u", (unsigned)cfg.node_id);
            return os_mbuf_append(ctxt->om, buf, (uint16_t)n) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
        }
        char val[16];
        if (read_mbuf_str(ctxt->om, val, sizeof(val)) != 0) return BLE_ATT_ERR_UNLIKELY;
        int nid = atoi(val);
        if (nid < 0 || nid > 4) return BLE_ATT_ERR_INVALID_ATTR_VALUE_LEN;
        return nvs_config_set_node_id((uint8_t)nid) == ESP_OK ? 0 : BLE_ATT_ERR_UNLIKELY;
    }

    if (ble_uuid_cmp(uuid, &CHR_SSID_UUID.u) == 0) {
        if (ctxt->op == BLE_GATT_ACCESS_OP_READ_CHR) {
            return os_mbuf_append(ctxt->om, cfg.wifi_ssid, (uint16_t)strlen(cfg.wifi_ssid)) == 0
                   ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
        }
        char val[33];
        if (read_mbuf_str(ctxt->om, val, sizeof(val)) != 0) return BLE_ATT_ERR_UNLIKELY;
        return nvs_config_set_wifi(val, NULL) == ESP_OK ? 0 : BLE_ATT_ERR_UNLIKELY;
    }

    if (ble_uuid_cmp(uuid, &CHR_PASS_UUID.u) == 0) {
        char val[65];
        if (read_mbuf_str(ctxt->om, val, sizeof(val)) != 0) return BLE_ATT_ERR_UNLIKELY;
        return nvs_config_set_wifi(NULL, val) == ESP_OK ? 0 : BLE_ATT_ERR_UNLIKELY;
    }

    if (ble_uuid_cmp(uuid, &CHR_HOST_IP_UUID.u) == 0) {
        if (ctxt->op == BLE_GATT_ACCESS_OP_READ_CHR) {
            return os_mbuf_append(ctxt->om, cfg.host_ip, (uint16_t)strlen(cfg.host_ip)) == 0
                   ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
        }
        char val[16];
        if (read_mbuf_str(ctxt->om, val, sizeof(val)) != 0) return BLE_ATT_ERR_UNLIKELY;
        return nvs_config_set_host_ip(val) == ESP_OK ? 0 : BLE_ATT_ERR_UNLIKELY;
    }

    if (ble_uuid_cmp(uuid, &CHR_REBOOT_UUID.u) == 0) {
        xTaskCreate(ble_reboot_task, "ble_reboot", 2048, NULL, 5, NULL);
        return 0;
    }

    if (ble_uuid_cmp(uuid, &CHR_STATUS_UUID.u) == 0) {
        char snap[sizeof(s_status_str)];
        if (s_ble_lock != NULL) xSemaphoreTake(s_ble_lock, portMAX_DELAY);
        snprintf(snap, sizeof(snap), "%s", s_status_str);
        if (s_ble_lock != NULL) xSemaphoreGive(s_ble_lock);
        return os_mbuf_append(ctxt->om, snap, (uint16_t)strlen(snap)) == 0
               ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
    }

    return BLE_ATT_ERR_UNLIKELY;
}

static const struct ble_gatt_svc_def s_gatt_svcs[] = {
    {
        .type = BLE_GATT_SVC_TYPE_PRIMARY,
        .uuid = &SVC_UUID.u,
        .characteristics = (struct ble_gatt_chr_def[]) {
            { .uuid = &CHR_NODE_ID_UUID.u, .access_cb = gatt_access_cb, .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_WRITE },
            { .uuid = &CHR_SSID_UUID.u,    .access_cb = gatt_access_cb, .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_WRITE },
            { .uuid = &CHR_PASS_UUID.u,    .access_cb = gatt_access_cb, .flags = BLE_GATT_CHR_F_WRITE },
            { .uuid = &CHR_HOST_IP_UUID.u, .access_cb = gatt_access_cb, .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_WRITE },
            { .uuid = &CHR_REBOOT_UUID.u,  .access_cb = gatt_access_cb, .flags = BLE_GATT_CHR_F_WRITE },
            { .uuid = &CHR_STATUS_UUID.u,  .access_cb = gatt_access_cb, .flags = BLE_GATT_CHR_F_READ },
            { 0 }
        },
    },
    { 0 }
};

static int gap_event_cb(struct ble_gap_event *ev, void *arg);

static void start_advertising(void) {
    uint8_t mfg_copy[sizeof(s_mfg_data)];
    if (s_ble_lock != NULL) xSemaphoreTake(s_ble_lock, portMAX_DELAY);
    memcpy(mfg_copy, s_mfg_data, sizeof(mfg_copy));
    if (s_ble_lock != NULL) xSemaphoreGive(s_ble_lock);

    struct ble_hs_adv_fields fields;
    memset(&fields, 0, sizeof(fields));
    fields.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    fields.name = (const uint8_t *)ble_svc_gap_device_name();
    fields.name_len = (uint8_t)strlen(ble_svc_gap_device_name());
    fields.name_is_complete = 1;
    fields.mfg_data = mfg_copy;
    fields.mfg_data_len = sizeof(mfg_copy);
    int rc = ble_gap_adv_set_fields(&fields);
    if (rc != 0) {
        ESP_LOGW(TAG, "ble_gap_adv_set_fields rc=%d", rc);
    }

    struct ble_gap_adv_params adv_params;
    memset(&adv_params, 0, sizeof(adv_params));
    adv_params.conn_mode = BLE_GAP_CONN_MODE_UND;
    adv_params.disc_mode = BLE_GAP_DISC_MODE_GEN;
    adv_params.itvl_min = BLE_GAP_ADV_ITVL_MS(500);
    adv_params.itvl_max = BLE_GAP_ADV_ITVL_MS(750);
    rc = ble_gap_adv_start(s_own_addr_type, NULL, BLE_HS_FOREVER, &adv_params, gap_event_cb, NULL);
    if (rc != 0 && rc != BLE_HS_EALREADY) {
        ESP_LOGW(TAG, "ble_gap_adv_start rc=%d", rc);
    }
}

static int gap_event_cb(struct ble_gap_event *ev, void *arg) {
    if (ev->type == BLE_GAP_EVENT_CONNECT) {
        s_connected = (ev->connect.status == 0);
        if (!s_connected) {
            start_advertising();
        }
    } else if (ev->type == BLE_GAP_EVENT_DISCONNECT || ev->type == BLE_GAP_EVENT_ADV_COMPLETE) {
        s_connected = false;
        start_advertising();
    }
    return 0;
}

static void on_ble_sync(void) {
    ble_hs_id_infer_auto(0, &s_own_addr_type);
    start_advertising();
    s_active = true;
    ESP_LOGI(TAG, "BLE provisioning & beacon active as '%s'", ble_svc_gap_device_name());
}

static void nimble_host_task(void *param) {
    nimble_port_run();
    nimble_port_freertos_deinit();
}

#endif /* BLE_PROV_ENABLE */

esp_err_t ble_prov_start(uint8_t node_id) {
#if !BLE_PROV_ENABLE
    ESP_LOGI(TAG, "BLE provisioning disabled");
    return ESP_OK;
#else
    s_ble_lock = xSemaphoreCreateMutex();
    if (s_ble_lock == NULL) {
        return ESP_ERR_NO_MEM;
    }
    s_node_id = node_id;
    s_mfg_data[2] = node_id;

    esp_err_t err = nimble_port_init();
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "nimble_port_init failed: %s", esp_err_to_name(err));
        return err;
    }

    char name[20];
    snprintf(name, sizeof(name), "DA3-Node-%u", (unsigned)node_id);
    ble_svc_gap_device_name_set(name);
    ble_svc_gap_init();
    ble_svc_gatt_init();
    ble_gatts_count_cfg(s_gatt_svcs);
    ble_gatts_add_svcs(s_gatt_svcs);

    ble_hs_cfg.sync_cb = on_ble_sync;
    nimble_port_freertos_init(nimble_host_task);
    return ESP_OK;
#endif
}

bool ble_prov_is_active(void) {
    return s_active;
}

void ble_prov_update_beacon(uint8_t node_id, const char *ip_str, int rssi, float temp_c, int batt_pct) {
#if BLE_PROV_ENABLE
    if (!s_active || s_ble_lock == NULL) {
        return;
    }
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (ip_str != NULL) {
        sscanf(ip_str, "%u.%u.%u.%u", &a, &b, &c, &d);
    }

    uint8_t mfg_copy[sizeof(s_mfg_data)];
    xSemaphoreTake(s_ble_lock, portMAX_DELAY);
    s_mfg_data[0] = 0xFF;
    s_mfg_data[1] = 0xFF;
    s_mfg_data[2] = node_id;
    s_mfg_data[3] = (uint8_t)a;
    s_mfg_data[4] = (uint8_t)b;
    s_mfg_data[5] = (uint8_t)c;
    s_mfg_data[6] = (uint8_t)d;
    s_mfg_data[7] = (uint8_t)(int8_t)(rssi < -127 ? -127 : (rssi > 0 ? 0 : rssi));
    s_mfg_data[8] = (uint8_t)(int8_t)(temp_c < -100.0f ? -128 : (int)temp_c);
    s_mfg_data[9] = (uint8_t)(int8_t)(batt_pct < 0 ? -1 : batt_pct);
    memcpy(mfg_copy, s_mfg_data, sizeof(mfg_copy));
    snprintf(s_status_str, sizeof(s_status_str), "id=%u ip=%s rssi=%d t=%.1fC bat=%d%%",
             (unsigned)node_id, ip_str ? ip_str : "", rssi, (double)temp_c, batt_pct);
    xSemaphoreGive(s_ble_lock);

    if (s_connected) {
        return;
    }
    struct ble_hs_adv_fields fields;
    memset(&fields, 0, sizeof(fields));
    fields.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    fields.name = (const uint8_t *)ble_svc_gap_device_name();
    fields.name_len = (uint8_t)strlen(ble_svc_gap_device_name());
    fields.name_is_complete = 1;
    fields.mfg_data = mfg_copy;
    fields.mfg_data_len = sizeof(mfg_copy);
    int rc = ble_gap_adv_set_fields(&fields);
    if (rc != 0) {
        ESP_LOGD(TAG, "beacon adv update rc=%d", rc);
    }
#endif
}
