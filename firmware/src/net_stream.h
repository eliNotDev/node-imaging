#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

typedef enum {
    NODE_MODE_TRIGGERED = 0,
    NODE_MODE_FREE      = 1,
} node_mode_t;

typedef struct {
    uint16_t seq;
    uint64_t host_ts_us;
    uint32_t host_ip_be;
    bool     has_host_ip;
} capture_req_t;

typedef struct {
    uint8_t     node_id;
    bool        wifi_connected;
    int         rssi;
    char        ip[16];
    char        host_ip[16];
    node_mode_t mode;
    uint32_t    frames_tx;
    uint32_t    tx_retries;
    uint32_t    tx_drops;
    bool        tsf_active;
    uint64_t    last_tsf_us;
    uint32_t    espnow_tx;
    uint32_t    espnow_rx;
} net_status_t;

esp_err_t net_stream_init(uint8_t node_id, QueueHandle_t capture_queue);
void      net_stream_set_node_id(uint8_t node_id);
void      net_stream_set_host_ip_be(uint32_t ip_be);
bool      net_stream_is_connected(void);
void      net_stream_wait_connected(void);
uint64_t  net_stream_get_hw_ts_us(bool *is_tsf);
int       net_stream_send_jpeg(uint16_t frame_id, const uint8_t *buf, size_t len, uint64_t ts_us);

node_mode_t net_stream_get_mode(void);
void        net_stream_set_mode(node_mode_t mode);
void        net_stream_get_status(net_status_t *out);
