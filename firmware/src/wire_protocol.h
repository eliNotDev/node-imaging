#pragma once

#include <stddef.h>
#include <stdint.h>

/* Pure C99/C11 wire contract shared with receiver_da3.py / protocol.py (host-testable).
 *
 * Data packet header (!BBHHHQ, 16 bytes big-endian):
 *   offset 0: magic      (uint8)  = 0xA5
 *   offset 1: node_id    (uint8)
 *   offset 2: frame_id   (uint16)
 *   offset 4: chunk_idx  (uint16)
 *   offset 6: total      (uint16)
 *   offset 8: ts_us      (uint64)  (bit 63 set ONLY on local esp_timer fallback)
 *
 * XOR FEC parity packet (!BBHHHQ + !BH, 19 bytes big-endian):
 *   offset 0:  magic       (uint8)  = 0xA7
 *   offset 1:  node_id     (uint8)
 *   offset 2:  frame_id    (uint16)
 *   offset 4:  group_start (uint16)
 *   offset 6:  total       (uint16)
 *   offset 8:  ts_us       (uint64)
 *   offset 16: group_len   (uint8)
 *   offset 17: xor_len     (uint16)
 *
 * Control packet (!BBHQ, 12 bytes big-endian):
 *   offset 0: magic      (uint8)  = 0xA6
 *   offset 1: cmd        (uint8)  0x01 = CAPTURE, 0x10 = SET_MODE
 *   offset 2: param      (uint16) seq (for CAPTURE) or mode (0=triggered, 1=free)
 *   offset 4: arg        (uint64) host_ts_us
 */

#define WIRE_DATA_MAGIC       ((uint8_t)0xA5)
#define WIRE_FEC_MAGIC        ((uint8_t)0xA7)
#define WIRE_DATA_HDR_SIZE    ((size_t)16)
#define WIRE_FEC_SUBHDR_SIZE  ((size_t)3)
#define WIRE_FEC_HDR_SIZE     (WIRE_DATA_HDR_SIZE + WIRE_FEC_SUBHDR_SIZE)
#define WIRE_CHUNK_SIZE       ((size_t)1400)
#define WIRE_FEC_GROUP_SIZE   ((size_t)8)
#define WIRE_MAX_PKT_SIZE     (WIRE_DATA_HDR_SIZE + WIRE_CHUNK_SIZE)
#define WIRE_FEC_MAX_PKT_SIZE (WIRE_FEC_HDR_SIZE + WIRE_CHUNK_SIZE)
#define WIRE_TS_LOCAL_FLAG    (1ULL << 63)

#define WIRE_CTRL_MAGIC       ((uint8_t)0xA6)
#define WIRE_CTRL_PKT_SIZE    ((size_t)12)

#define WIRE_CMD_CAPTURE      ((uint8_t)0x01)
#define WIRE_CMD_SET_MODE     ((uint8_t)0x10)

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(WIRE_DATA_HDR_SIZE == 16, "WIRE_DATA_HDR_SIZE must match !BBHHHQ");
_Static_assert(WIRE_FEC_HDR_SIZE == 19, "WIRE_FEC_HDR_SIZE must match !BBHHHQ + !BH");
_Static_assert(WIRE_FEC_MAX_PKT_SIZE <= 1472, "FEC packet must fit inside standard UDP MTU");
_Static_assert(WIRE_CTRL_PKT_SIZE == 12, "WIRE_CTRL_PKT_SIZE must match !BBHQ");
#endif

typedef struct {
    uint8_t  magic;
    uint8_t  cmd;
    uint16_t param;
    uint64_t arg;
} wire_ctrl_pkt_t;

static inline void wire_put_be16(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)((v >> 8) & 0xFFU);
    dst[1] = (uint8_t)(v & 0xFFU);
}

static inline void wire_put_be64(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)((v >> 56) & 0xFFULL);
    dst[1] = (uint8_t)((v >> 48) & 0xFFULL);
    dst[2] = (uint8_t)((v >> 40) & 0xFFULL);
    dst[3] = (uint8_t)((v >> 32) & 0xFFULL);
    dst[4] = (uint8_t)((v >> 24) & 0xFFULL);
    dst[5] = (uint8_t)((v >> 16) & 0xFFULL);
    dst[6] = (uint8_t)((v >> 8) & 0xFFULL);
    dst[7] = (uint8_t)(v & 0xFFULL);
}

static inline uint16_t wire_get_be16(const uint8_t *src) {
    return (uint16_t)(((uint16_t)src[0] << 8) | (uint16_t)src[1]);
}

static inline uint64_t wire_get_be64(const uint8_t *src) {
    return ((uint64_t)src[0] << 56) |
           ((uint64_t)src[1] << 48) |
           ((uint64_t)src[2] << 40) |
           ((uint64_t)src[3] << 32) |
           ((uint64_t)src[4] << 24) |
           ((uint64_t)src[5] << 16) |
           ((uint64_t)src[6] << 8) |
           ((uint64_t)src[7]);
}

static inline void wire_pack_data_hdr(
    uint8_t *out16,
    uint8_t  node_id,
    uint16_t frame_id,
    uint16_t chunk_idx,
    uint16_t total_chunks,
    uint64_t ts_us
) {
    out16[0] = WIRE_DATA_MAGIC;
    out16[1] = node_id;
    wire_put_be16(out16 + 2, frame_id);
    wire_put_be16(out16 + 4, chunk_idx);
    wire_put_be16(out16 + 6, total_chunks);
    wire_put_be64(out16 + 8, ts_us);
}

static inline void wire_pack_fec_hdr(
    uint8_t *out19,
    uint8_t  node_id,
    uint16_t frame_id,
    uint16_t group_start,
    uint16_t total_chunks,
    uint64_t ts_us,
    uint8_t  group_len,
    uint16_t xor_len
) {
    out19[0] = WIRE_FEC_MAGIC;
    out19[1] = node_id;
    wire_put_be16(out19 + 2, frame_id);
    wire_put_be16(out19 + 4, group_start);
    wire_put_be16(out19 + 6, total_chunks);
    wire_put_be64(out19 + 8, ts_us);
    out19[16] = group_len;
    wire_put_be16(out19 + 17, xor_len);
}

static inline int wire_unpack_ctrl_pkt(
    const uint8_t *buf,
    size_t len,
    wire_ctrl_pkt_t *out
) {
    if (buf == NULL || out == NULL || len < WIRE_CTRL_PKT_SIZE) {
        return -1;
    }
    if (buf[0] != WIRE_CTRL_MAGIC) {
        return -2;
    }
    out->magic = buf[0];
    out->cmd   = buf[1];
    out->param = wire_get_be16(buf + 2);
    out->arg   = wire_get_be64(buf + 4);
    return 0;
}
