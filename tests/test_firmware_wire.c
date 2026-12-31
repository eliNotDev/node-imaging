#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "wire_protocol.h"

int main(void) {
    /* 1. Data header packing */
    uint8_t dhdr[WIRE_DATA_HDR_SIZE];
    uint64_t tsf = 0x0102030405060708ULL;
    wire_pack_data_hdr(dhdr, 3, 0xABCD, 5, 12, tsf);
    assert(dhdr[0] == 0xA5);
    assert(dhdr[1] == 3);
    assert(dhdr[2] == 0xAB && dhdr[3] == 0xCD);
    assert(dhdr[4] == 0x00 && dhdr[5] == 0x05);
    assert(dhdr[6] == 0x00 && dhdr[7] == 0x0C);
    assert(wire_get_be64(dhdr + 8) == tsf);

    /* 2. FEC header packing + local clock flag */
    uint8_t fhdr[WIRE_FEC_HDR_SIZE];
    uint64_t local_ts = 123456789ULL | WIRE_TS_LOCAL_FLAG;
    wire_pack_fec_hdr(fhdr, 2, 7, 8, 10, local_ts, 2, 333);
    assert(fhdr[0] == 0xA7);
    assert(fhdr[1] == 2);
    assert(wire_get_be16(fhdr + 2) == 7);
    assert(wire_get_be16(fhdr + 4) == 8);
    assert(wire_get_be16(fhdr + 6) == 10);
    assert(wire_get_be64(fhdr + 8) == local_ts);
    assert((wire_get_be64(fhdr + 8) & WIRE_TS_LOCAL_FLAG) != 0);
    assert(fhdr[16] == 2);
    assert(wire_get_be16(fhdr + 17) == 333);

    /* 3. Control packet unpacking */
    uint8_t cpkt[WIRE_CTRL_PKT_SIZE] = {
        0xA6, WIRE_CMD_CAPTURE, 0x12, 0x34,
        0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05
    };
    wire_ctrl_pkt_t out;
    assert(wire_unpack_ctrl_pkt(cpkt, sizeof(cpkt), &out) == 0);
    assert(out.cmd == WIRE_CMD_CAPTURE);
    assert(out.param == 0x1234);
    assert(out.arg == 0x0000000102030405ULL);

    /* Reject bad magic / short buffer */
    cpkt[0] = 0x00;
    assert(wire_unpack_ctrl_pkt(cpkt, sizeof(cpkt), &out) != 0);
    assert(wire_unpack_ctrl_pkt(cpkt, 4, &out) != 0);

    printf("wire_protocol.h C tests PASSED\n");
    return 0;
}
