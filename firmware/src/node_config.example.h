#pragma once

/* Copy this file to src/node_config.h and fill in your Wi-Fi credentials.
 * src/node_config.h is gitignored so credentials are never committed.
 */

#ifndef WIFI_SSID
#define WIFI_SSID       "YOUR_WIFI_SSID"
#endif

#ifndef WIFI_PASS
#define WIFI_PASS       "YOUR_WIFI_PASSWORD"
#endif

/* Default node ID (0..4). Can be overridden at flash time via:
 *   ./flash_node.sh 2 /dev/ttyACM0
 * Once flashed, the ID is saved in NVS so future OTA updates keep it.
 */
#ifndef NODE_ID
#define NODE_ID         0
#endif

/* Optional laptop LAN IP (e.g., "192.168.1.50").
 * Leave "" to auto-discover the host IP from the first UDP :5006 trigger packet.
 */
#ifndef HOST_IP
#define HOST_IP         ""
#endif

#ifndef DATA_PORT
#define DATA_PORT       5005
#endif

#ifndef CTRL_PORT
#define CTRL_PORT       5006
#endif

#ifndef OTA_PORT
#define OTA_PORT        8081
#endif

/* 2.4 GHz Wi-Fi pacing & stagger (reduces RF burst contention across 5 nodes) */
#ifndef STAGGER_MS
#define STAGGER_MS      35
#endif

#ifndef CHUNK_PACE_US
#define CHUNK_PACE_US   450
#endif

/* OV5640 capture settings (lower JPEG_QUALITY = higher image quality) */
#ifndef JPEG_QUALITY
#define JPEG_QUALITY    12
#endif

#ifndef XCLK_HZ
#define XCLK_HZ         20000000
#endif

#ifndef CAM_VFLIP
#define CAM_VFLIP       0
#endif

#ifndef CAM_HMIRROR
#define CAM_HMIRROR     0
#endif

/* Free-streaming FPS (used only in calibration / "free" mode) */
#ifndef FREE_FPS
#define FREE_FPS        4
#endif

/* Onboard WS2812 RGB LED (GPIO 48) brightness (0..255) */
#ifndef RGB_LED_BRIGHTNESS
#define RGB_LED_BRIGHTNESS 28
#endif

/* Battery voltage divider ratio on BATT_ADC_CHANNEL (e.g., 2.0 for 100k/100k divider) */
#ifndef BATT_DIVIDER_RATIO
#define BATT_DIVIDER_RATIO 2.0f
#endif

/* Sub-ms ESP-NOW broadcast shutter sync (leader relays UDP :5006 trigger to peers) */
#ifndef ESPNOW_SYNC_ENABLE
#define ESPNOW_SYNC_ENABLE 1
#endif

#ifndef ESPNOW_LEADER_NODE_ID
#define ESPNOW_LEADER_NODE_ID 0
#endif

/* BLE 5.0 (NimBLE) provisioning GATT service + discovery beacon */
#ifndef BLE_PROV_ENABLE
#define BLE_PROV_ENABLE 1
#endif

/* On-node 1/8-scale JPEG edge motion, sharpness & settle detector */
#ifndef EDGE_GATE_ENABLE
#define EDGE_GATE_ENABLE 1
#endif

#ifndef EDGE_MOVE_THRESH
#define EDGE_MOVE_THRESH 12.0f
#endif

#ifndef EDGE_SETTLE_THRESH
#define EDGE_SETTLE_THRESH 4.0f
#endif

#ifndef EDGE_MIN_SHARP
#define EDGE_MIN_SHARP 20.0f
#endif

/* Optional XOR FEC parity chunk every 8 data chunks (recovers any 1 lost packet per group) */
#ifndef FEC_ENABLE
#define FEC_ENABLE      1
#endif

/* Optional bearer token checked via X-Auth-Token header on HTTP POST /ota and /config */
#ifndef OTA_AUTH_TOKEN
#define OTA_AUTH_TOKEN  ""
#endif

#ifndef FW_VERSION
#define FW_VERSION      "1.2.0"
#endif
