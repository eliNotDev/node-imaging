#include "net_stream.h"
#include "camera_ctrl.h"
#include "config_loader.h"
#include "nvs_config.h"
#include "wire_protocol.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"

static const char *TAG = "net_stream";

#define WIFI_CONNECTED_BIT   BIT0
#define CAP_DEDUP_WINDOW_US  200000LL /* 200 ms: suppresses UDP/ESP-NOW dupes, allows >=550 ms retries */

static const uint8_t BCAST_MAC[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

typedef struct __attribute__((packed)) {
    uint8_t  magic;
    uint8_t  cmd;
    uint16_t seq;
    uint64_t host_ts_us;
    uint8_t  sender_id;
    uint8_t  has_host_ip;
    uint8_t  reserved[2];
    uint32_t host_ip_be;
} espnow_sync_pkt_t;

static EventGroupHandle_t s_wifi_events;
static SemaphoreHandle_t  s_state_lock;
static portMUX_TYPE       s_cap_mux = portMUX_INITIALIZER_UNLOCKED;
static QueueHandle_t      s_capture_queue;

static volatile uint8_t   s_node_id = 0;
static volatile bool      s_wifi_connected = false;
static volatile int       s_mode = NODE_MODE_TRIGGERED;

static char               s_my_ip[16] = "0.0.0.0";
static char               s_host_ip[16] = "";
static struct sockaddr_in s_host_addr;
static bool               s_has_host = false;

static int                s_tx_sock = -1;
static uint8_t           *s_fec_buf = NULL;
static uint32_t           s_frames_tx = 0;
static uint32_t           s_tx_retries = 0;
static uint32_t           s_tx_drops = 0;
static bool               s_checkin_pending = false;

static bool               s_tsf_active = false;
static uint64_t           s_last_tsf_us = 0;

static bool               s_espnow_ready = false;
static uint32_t           s_espnow_tx = 0;
static uint32_t           s_espnow_rx = 0;

/* Protected by s_cap_mux (safe from Wi-Fi task espnow_recv_cb without blocking). */
static bool               s_has_cap_seq = false;
static uint16_t           s_last_cap_seq = 0;
static int64_t            s_last_cap_us = 0;
static uint32_t           s_espnow_rx_isr = 0;

static void set_host_ip_locked(const char *ip_str) {
    if (ip_str == NULL || ip_str[0] == '\0') {
        return;
    }
    struct in_addr addr;
    if (inet_pton(AF_INET, ip_str, &addr) != 1) {
        return;
    }
    if (!s_has_host || strcmp(s_host_ip, ip_str) != 0) {
        snprintf(s_host_ip, sizeof(s_host_ip), "%s", ip_str);
        memset(&s_host_addr, 0, sizeof(s_host_addr));
        s_host_addr.sin_family = AF_INET;
        s_host_addr.sin_port = htons(DATA_PORT);
        s_host_addr.sin_addr = addr;
        s_has_host = true;
        ESP_LOGI(TAG, "Host data target set -> %s:%d", s_host_ip, DATA_PORT);
    }
}

void net_stream_set_node_id(uint8_t node_id) {
    s_node_id = node_id;
}

void net_stream_set_host_ip_be(uint32_t ip_be) {
    if (ip_be == 0 || s_state_lock == NULL) {
        return;
    }
    struct in_addr addr;
    addr.s_addr = ip_be;
    char ip_str[16];
    if (inet_ntop(AF_INET, &addr, ip_str, sizeof(ip_str)) == NULL) {
        return;
    }
    xSemaphoreTake(s_state_lock, portMAX_DELAY);
    set_host_ip_locked(ip_str);
    xSemaphoreGive(s_state_lock);
}

static void dispatch_capture_dedup(
    uint16_t seq,
    uint64_t host_ts_us,
    bool from_espnow,
    bool has_host_ip,
    uint32_t host_ip_be
) {
    int64_t now_us = esp_timer_get_time();
    bool fire = false;

    /* Non-blocking critical section: safe inside ESP-NOW Wi-Fi driver callback. */
    taskENTER_CRITICAL(&s_cap_mux);
    if (from_espnow) {
        s_espnow_rx_isr++;
    }
    bool recent_dup = s_has_cap_seq && (s_last_cap_seq == seq) && ((now_us - s_last_cap_us) < CAP_DEDUP_WINDOW_US);
    if (!recent_dup) {
        s_has_cap_seq = true;
        s_last_cap_seq = seq;
        s_last_cap_us = now_us;
        fire = true;
    }
    taskEXIT_CRITICAL(&s_cap_mux);

    if (fire && s_capture_queue != NULL) {
        capture_req_t req = {
            .seq = seq,
            .host_ts_us = host_ts_us,
            .host_ip_be = host_ip_be,
            .has_host_ip = has_host_ip,
        };
        xQueueOverwrite(s_capture_queue, &req);
    }
}

#if ESPNOW_SYNC_ENABLE
static void espnow_recv_cb(const esp_now_recv_info_t *info, const uint8_t *data, int data_len) {
    if (data == NULL || data_len < (int)sizeof(espnow_sync_pkt_t)) {
        return;
    }
    espnow_sync_pkt_t pkt;
    memcpy(&pkt, data, sizeof(pkt));
    if (pkt.magic != WIRE_CTRL_MAGIC || pkt.cmd != WIRE_CMD_CAPTURE) {
        return;
    }
    if (pkt.sender_id == s_node_id) {
        return;
    }
    dispatch_capture_dedup(pkt.seq, pkt.host_ts_us, true, pkt.has_host_ip != 0, pkt.host_ip_be);
}

static void init_espnow_once(void) {
    if (s_espnow_ready) {
        return;
    }
    if (esp_now_init() != ESP_OK) {
        ESP_LOGW(TAG, "esp_now_init failed");
        return;
    }
    esp_now_register_recv_cb(espnow_recv_cb);

    esp_now_peer_info_t peer;
    memset(&peer, 0, sizeof(peer));
    memcpy(peer.peer_addr, BCAST_MAC, 6);
    peer.channel = 0; /* follow current STA channel */
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    if (esp_now_add_peer(&peer) != ESP_OK) {
        ESP_LOGW(TAG, "esp_now_add_peer broadcast failed");
        return;
    }
    s_espnow_ready = true;
    ESP_LOGI(TAG, "ESP-NOW sub-ms shutter sync ready (leader=%d)", (int)ESPNOW_LEADER_NODE_ID);
}

static void espnow_broadcast_capture(uint16_t seq, uint64_t host_ts_us, uint32_t host_ip_be, bool has_host_ip) {
    if (!s_espnow_ready || s_node_id != ESPNOW_LEADER_NODE_ID) {
        return;
    }
    espnow_sync_pkt_t pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.magic = WIRE_CTRL_MAGIC;
    pkt.cmd = WIRE_CMD_CAPTURE;
    pkt.seq = seq;
    pkt.host_ts_us = host_ts_us;
    pkt.sender_id = s_node_id;
    pkt.has_host_ip = has_host_ip ? 1 : 0;
    pkt.host_ip_be = host_ip_be;
    if (esp_now_send(BCAST_MAC, (const uint8_t *)&pkt, sizeof(pkt)) == ESP_OK) {
        xSemaphoreTake(s_state_lock, portMAX_DELAY);
        s_espnow_tx++;
        xSemaphoreGive(s_state_lock);
    }
}
#endif /* ESPNOW_SYNC_ENABLE */

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        s_wifi_connected = false;
        xEventGroupClearBits(s_wifi_events, WIFI_CONNECTED_BIT);
        ESP_LOGW(TAG, "Wi-Fi disconnected; reconnecting...");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)data;
        node_runtime_cfg_t rcfg;
        nvs_config_get(&rcfg);
        xSemaphoreTake(s_state_lock, portMAX_DELAY);
        snprintf(s_my_ip, sizeof(s_my_ip), IPSTR, IP2STR(&ev->ip_info.ip));
        if (rcfg.host_ip[0] != '\0') {
            set_host_ip_locked(rcfg.host_ip);
            s_checkin_pending = true;
        }
        xSemaphoreGive(s_state_lock);

        s_wifi_connected = true;
        xEventGroupSetBits(s_wifi_events, WIFI_CONNECTED_BIT);
        ESP_LOGI(TAG, "Node %u connected: IP=%s", (unsigned)s_node_id, s_my_ip);
#if ESPNOW_SYNC_ENABLE
        init_espnow_once();
#endif
    }
}

static void send_checkin_if_needed(void) {
    bool do_checkin = false;
    xSemaphoreTake(s_state_lock, portMAX_DELAY);
    if (s_checkin_pending && s_has_host) {
        do_checkin = true;
        s_checkin_pending = false;
    }
    xSemaphoreGive(s_state_lock);
    if (!do_checkin) {
        return;
    }
    camera_fb_t *fb = camera_ctrl_capture();
    if (fb != NULL) {
        bool is_tsf = false;
        uint64_t ts_us = net_stream_get_hw_ts_us(&is_tsf);
        net_stream_send_jpeg(0, fb->buf, fb->len, ts_us);
        camera_ctrl_return(fb);
        ESP_LOGI(TAG, "Sent initial check-in frame to %s:%d (tsf=%d)", s_host_ip, DATA_PORT, is_tsf ? 1 : 0);
    }
}

static void ctrl_listener_task(void *arg) {
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (sock < 0) {
        ESP_LOGE(TAG, "Failed creating control socket: errno=%d", errno);
        vTaskDelete(NULL);
        return;
    }

    int reuse = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    /* Periodic timeout so boot check-in fires promptly after GOT_IP. */
    struct timeval tv = {.tv_sec = 0, .tv_usec = 200000};
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    struct sockaddr_in bind_addr;
    memset(&bind_addr, 0, sizeof(bind_addr));
    bind_addr.sin_family = AF_INET;
    bind_addr.sin_port = htons(CTRL_PORT);
    bind_addr.sin_addr.s_addr = htonl(INADDR_ANY);

    if (bind(sock, (struct sockaddr *)&bind_addr, sizeof(bind_addr)) < 0) {
        ESP_LOGE(TAG, "Control bind :%d failed: errno=%d", CTRL_PORT, errno);
        close(sock);
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGI(TAG, "Listening for UDP control packets on :%d", CTRL_PORT);

    uint8_t rx_buf[128];
    struct sockaddr_in src_addr;
    socklen_t src_len;

    for (;;) {
        if (s_wifi_connected) {
            send_checkin_if_needed();
        }
        src_len = sizeof(src_addr);
        int n = recvfrom(sock, rx_buf, sizeof(rx_buf), 0, (struct sockaddr *)&src_addr, &src_len);
        if (n < (int)WIRE_CTRL_PKT_SIZE) {
            continue;
        }
        wire_ctrl_pkt_t pkt;
        if (wire_unpack_ctrl_pkt(rx_buf, (size_t)n, &pkt) != 0) {
            continue;
        }

        uint32_t src_ip_be = src_addr.sin_addr.s_addr;
        char src_ip[16];
        bool has_src = (inet_ntop(AF_INET, &src_addr.sin_addr, src_ip, sizeof(src_ip)) != NULL);
        if (has_src) {
            xSemaphoreTake(s_state_lock, portMAX_DELAY);
            if (!s_has_host || strcmp(s_host_ip, src_ip) != 0) {
                set_host_ip_locked(src_ip);
            }
            xSemaphoreGive(s_state_lock);
        }

        if (pkt.cmd == WIRE_CMD_CAPTURE) {
#if ESPNOW_SYNC_ENABLE
            espnow_broadcast_capture(pkt.param, pkt.arg, src_ip_be, has_src);
#endif
            dispatch_capture_dedup(pkt.param, pkt.arg, false, has_src, src_ip_be);
        } else if (pkt.cmd == WIRE_CMD_SET_MODE) {
            net_stream_set_mode(pkt.param == 1 ? NODE_MODE_FREE : NODE_MODE_TRIGGERED);
        }
    }
}

esp_err_t net_stream_init(uint8_t node_id, QueueHandle_t capture_queue) {
    s_node_id = node_id;
    s_capture_queue = capture_queue;
    s_wifi_events = xEventGroupCreate();
    s_state_lock = xSemaphoreCreateMutex();
    if (s_wifi_events == NULL || s_state_lock == NULL) {
        return ESP_ERR_NO_MEM;
    }

#if FEC_ENABLE
    s_fec_buf = (uint8_t *)malloc(WIRE_CHUNK_SIZE);
    if (s_fec_buf == NULL) {
        ESP_LOGW(TAG, "Failed allocating FEC scratch buffer; continuing without FEC");
    }
#endif

    node_runtime_cfg_t rcfg;
    nvs_config_get(&rcfg);
    if (rcfg.host_ip[0] != '\0') {
        xSemaphoreTake(s_state_lock, portMAX_DELAY);
        set_host_ip_locked(rcfg.host_ip);
        xSemaphoreGive(s_state_lock);
    }

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t wifi_cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&wifi_cfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    wifi_config_t sta_cfg;
    memset(&sta_cfg, 0, sizeof(sta_cfg));
    size_t ssid_len = strnlen(rcfg.wifi_ssid, sizeof(sta_cfg.sta.ssid));
    size_t pass_len = strnlen(rcfg.wifi_pass, sizeof(sta_cfg.sta.password));
    memcpy(sta_cfg.sta.ssid, rcfg.wifi_ssid, ssid_len);
    memcpy(sta_cfg.sta.password, rcfg.wifi_pass, pass_len);
    sta_cfg.sta.threshold.authmode = (pass_len == 0) ? WIFI_AUTH_OPEN : WIFI_AUTH_WPA2_PSK;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    s_tx_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (s_tx_sock < 0) {
        ESP_LOGE(TAG, "Failed creating TX UDP socket: errno=%d", errno);
        return ESP_FAIL;
    }

    /* Pin UDP control listener to Core 0 (alongside Wi-Fi & NimBLE stacks). */
    xTaskCreatePinnedToCore(ctrl_listener_task, "udp_ctrl", 4096, NULL, 6, NULL, 0);
    return ESP_OK;
}

bool net_stream_is_connected(void) {
    return s_wifi_connected;
}

void net_stream_wait_connected(void) {
    xEventGroupWaitBits(s_wifi_events, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, portMAX_DELAY);
}

uint64_t net_stream_get_hw_ts_us(bool *is_tsf) {
    if (s_wifi_connected) {
        int64_t tsf = esp_wifi_get_tsf_time(WIFI_IF_STA);
        if (tsf > 0) {
            uint64_t u = (uint64_t)tsf & ~WIRE_TS_LOCAL_FLAG;
            xSemaphoreTake(s_state_lock, portMAX_DELAY);
            s_tsf_active = true;
            s_last_tsf_us = u;
            xSemaphoreGive(s_state_lock);
            if (is_tsf != NULL) *is_tsf = true;
            return u;
        }
    }
    if (is_tsf != NULL) *is_tsf = false;
    return ((uint64_t)esp_timer_get_time()) | WIRE_TS_LOCAL_FLAG;
}

static int send_iov2(const struct sockaddr_in *dst, const uint8_t *hdr, size_t hdr_len, const uint8_t *body, size_t body_len) {
    struct iovec iov[2];
    iov[0].iov_base = (void *)hdr;
    iov[0].iov_len = hdr_len;
    iov[1].iov_base = (void *)body;
    iov[1].iov_len = body_len;

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_name = (void *)dst;
    msg.msg_namelen = sizeof(*dst);
    msg.msg_iov = iov;
    msg.msg_iovlen = 2;

    int expected = (int)(hdr_len + body_len);
    int sent = -1;
    for (int attempt = 0; attempt < 5; ++attempt) {
        sent = sendmsg(s_tx_sock, &msg, 0);
        if (sent == expected) {
            return 0;
        }
        if (errno == ENOMEM || errno == EAGAIN || errno == EWOULDBLOCK) {
            xSemaphoreTake(s_state_lock, portMAX_DELAY);
            s_tx_retries++;
            xSemaphoreGive(s_state_lock);
            vTaskDelay(pdMS_TO_TICKS(2));
            continue;
        }
        break;
    }
    return -1;
}

int net_stream_send_jpeg(uint16_t frame_id, const uint8_t *buf, size_t len, uint64_t ts_us) {
    if (!s_wifi_connected || s_tx_sock < 0 || buf == NULL || len == 0) {
        return -1;
    }

    struct sockaddr_in dst;
    bool has_host;
    xSemaphoreTake(s_state_lock, portMAX_DELAY);
    has_host = s_has_host;
    dst = s_host_addr;
    xSemaphoreGive(s_state_lock);

    if (!has_host) {
        return -2;
    }

    uint16_t total = (uint16_t)((len + WIRE_CHUNK_SIZE - 1) / WIRE_CHUNK_SIZE);
    uint8_t nid = s_node_id;
    uint8_t hdr[WIRE_DATA_HDR_SIZE];
    int dropped_chunks = 0;

#if FEC_ENABLE
    bool use_fec = (s_fec_buf != NULL);
    uint16_t fec_gstart = 0;
    uint8_t fec_glen = 0;
    uint16_t fec_xor_len = 0;
    size_t fec_max_len = 0;
#endif

    for (uint16_t idx = 0; idx < total; ++idx) {
        size_t offset = (size_t)idx * WIRE_CHUNK_SIZE;
        size_t part_len = len - offset;
        if (part_len > WIRE_CHUNK_SIZE) {
            part_len = WIRE_CHUNK_SIZE;
        }
        const uint8_t *part_ptr = buf + offset;

        wire_pack_data_hdr(hdr, nid, frame_id, idx, total, ts_us);
        if (send_iov2(&dst, hdr, sizeof(hdr), part_ptr, part_len) != 0) {
            dropped_chunks++;
        }

#if FEC_ENABLE
        if (use_fec) {
            if (fec_glen == 0) {
                fec_gstart = idx;
                fec_xor_len = 0;
                fec_max_len = 0;
                memset(s_fec_buf, 0, WIRE_CHUNK_SIZE);
            }
            fec_xor_len ^= (uint16_t)part_len;
            if (part_len > fec_max_len) {
                fec_max_len = part_len;
            }
            for (size_t b = 0; b < part_len; ++b) {
                s_fec_buf[b] ^= part_ptr[b];
            }
            fec_glen++;

            if (fec_glen == WIRE_FEC_GROUP_SIZE || (uint16_t)(idx + 1) == total) {
                uint8_t fec_hdr[WIRE_FEC_HDR_SIZE];
                wire_pack_fec_hdr(fec_hdr, nid, frame_id, fec_gstart, total, ts_us, fec_glen, fec_xor_len);
                send_iov2(&dst, fec_hdr, sizeof(fec_hdr), s_fec_buf, fec_max_len);
                fec_glen = 0;
            }
        }
#endif

        /* Non-busy-wait pacing: yield 1 ms tick every 2 chunks (cuts Core 1 heat & battery draw). */
        if (CHUNK_PACE_US > 0 && ((idx & 1U) == 1U) && (uint16_t)(idx + 1) < total) {
            vTaskDelay(1);
        }
    }

    xSemaphoreTake(s_state_lock, portMAX_DELAY);
    if (dropped_chunks == 0) {
        s_frames_tx++;
    } else {
        s_tx_drops++;
    }
    xSemaphoreGive(s_state_lock);

    return dropped_chunks == 0 ? 0 : -3;
}

node_mode_t net_stream_get_mode(void) {
    return (node_mode_t)s_mode;
}

void net_stream_set_mode(node_mode_t mode) {
    s_mode = (int)mode;
    ESP_LOGI(TAG, "Capture mode -> %s", mode == NODE_MODE_FREE ? "FREE" : "TRIGGERED");
}

void net_stream_get_status(net_status_t *out) {
    if (out == NULL) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->node_id = s_node_id;
    out->wifi_connected = s_wifi_connected;
    out->mode = (node_mode_t)s_mode;

    wifi_ap_record_t ap;
    if (s_wifi_connected && esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
        out->rssi = ap.rssi;
    }

    taskENTER_CRITICAL(&s_cap_mux);
    s_espnow_rx = s_espnow_rx_isr;
    taskEXIT_CRITICAL(&s_cap_mux);

    xSemaphoreTake(s_state_lock, portMAX_DELAY);
    snprintf(out->ip, sizeof(out->ip), "%s", s_my_ip);
    snprintf(out->host_ip, sizeof(out->host_ip), "%s", s_has_host ? s_host_ip : "");
    out->frames_tx = s_frames_tx;
    out->tx_retries = s_tx_retries;
    out->tx_drops = s_tx_drops;
    out->tsf_active = s_tsf_active;
    out->last_tsf_us = s_last_tsf_us;
    out->espnow_tx = s_espnow_tx;
    out->espnow_rx = s_espnow_rx;
    xSemaphoreGive(s_state_lock);
}
