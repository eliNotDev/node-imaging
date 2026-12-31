#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

typedef enum {
    EDGE_IDLE = 0,
    EDGE_MOVING,
    EDGE_SETTLED,
} edge_state_t;

typedef struct {
    edge_state_t state;
    float        mad;
    float        sharpness;
    bool         should_tx;
    bool         just_settled;
} edge_result_t;

typedef struct {
    edge_state_t state;
    float        last_mad;
    float        last_sharpness;
    uint32_t     settle_count;
} edge_stats_t;

esp_err_t   edge_gate_init(void);
void        edge_gate_analyze(const uint8_t *jpeg_buf, size_t jpeg_len, edge_result_t *out);
void        edge_gate_get_stats(edge_stats_t *out);
const char *edge_state_name(edge_state_t st);
