# ESP32-S3 + OV5640 Firmware (PlatformIO + ESP-IDF)

Production C firmware for the **Freenove ESP32-S3 WROOM CAM (FNK0085 — N16R8)** streaming calibrated SVGA (`800×600`) JPEG frames over 2.4 GHz Wi-Fi to `receiver_da3.py`.

## Wire Contract
* **Data stream (`UDP :5005`, node → laptop):** 16-byte big-endian `!BBHHHQ` header (`magic=0xA5`, `node_id`, `frame_id`, `chunk_idx`, `total`, `ts_us`) + up to `1400 B` JPEG payload chunk.
* **Control channel (`UDP :5006`, laptop → node):** 12-byte big-endian `!BBHQ` packet (`magic=0xA6`, `cmd`, `param`, `arg`).
  * `0x01` (`CMD_CAPTURE`): trigger synchronized shutter; node replies staggered by `node_id * STAGGER_MS`.
  * `0x10` (`CMD_SET_MODE`): `param=0` triggered, `param=1` free-running (`FREE_FPS`).
* **Status, Control & OTA (`HTTP :8081`):**
  * `GET /status` — JSON telemetry (`node_id`, `ip`, `rssi`, `temp_c`, `batt_mv`, `batt_pct`, `tsf_active`, `espnow_tx`, `espnow_rx`, `edge_state`, `edge_mad`, `edge_sharp`, `edge_settles`, `ble_active`, `free_heap`, `free_psram`, `frames_tx`, `tx_retries`, `tx_drops`, `mode`, `exposure_locked`, `host_ip`, `fw_version`).
  * `POST /mode?v=triggered|free` — switch mode live (useful during calibration).
  * `POST /exposure?lock=1|0` — lock/unlock auto-exposure, gain, and white balance.
  * `POST /config?node_id=X&ssid=S&pass=P&host_ip=IP&reboot=1` — persist runtime config into NVS (zero-recompile single-binary provisioning).
  * `POST /ota` — stream raw `firmware.bin` into the inactive OTA partition and reboot.

## On-Chip ESP32-S3 Features (v1.1.0)
* **Wi-Fi TSF hardware timestamps (`esp_wifi_get_tsf_time`):** Stamps true AP-locked microsecond shutter time right when `esp_camera_fb_get()` returns (fallback: `esp_timer_get_time`).
* **ESP-NOW sub-ms shutter sync:** Leader node (`ESPNOW_LEADER_NODE_ID`, default `0`) relays incoming UDP `:5006` `CMD_CAPTURE` triggers over peer-to-peer ESP-NOW broadcast (`FF:FF:FF:FF:FF:FF`) with sequence deduplication.
* **BLE 5.0 NimBLE provisioning & beacon:** Advertises `DA3-Node-<id>` with compact telemetry mfg data (`node_id`, IP, RSSI, temp, battery %) and exposes a 128-bit GATT provisioning service (`NODE_ID`, `SSID`, `PASS`, `HOST_IP`, `REBOOT`, `STATUS`).
* **1/8-scale JPEG edge gate (`edge_gate.c`):** Uses `esp_jpeg_decode` (`JPEG_IMAGE_SCALE_1_8`) into PSRAM to compute motion MAD, Laplacian sharpness, and `IDLE → MOVING → SETTLED` transitions (skips redundant/blurry frames in `free` mode).
* **WS2812 RGB LED (`GPIO 48`) + Health Telemetry (`hw_periph.c`):** Matches dashboard node colors (`cyan`, `purple`, `green`, `amber`, `rose`), flashes on capture, shows orange while moving / green on settle / red on error; reads internal die temperature and 12-bit SAR ADC battery voltage (`ADC1_CH0` / `GPIO 1`, optional 2:1 divider).

## USB Serial Provisioning (single binary for all 5 boards)
At `115200` baud on the serial monitor, you can inspect or change NVS settings without reflashing:
```text
show
set node_id 2
set ssid MyWiFi
set pass MyPassword
set host_ip 192.168.1.50
reboot
```

## 1. Install PlatformIO CLI
```bash
uv tool install platformio
# or: pipx install platformio
```
*(First build downloads the Espressif32 ESP-IDF toolchain — ~1.5–2 GB.)*

## 2. Configure Wi-Fi Credentials
```bash
cd firmware
cp src/node_config.example.h src/node_config.h
```
Edit `src/node_config.h` (gitignored):
* Set `WIFI_SSID` and `WIFI_PASS`.
* Leave `HOST_IP ""` to auto-discover your laptop from the first `UDP :5006` trigger broadcast, **or** set your laptop's LAN IP (e.g. `"192.168.1.50"`) for an instant check-in frame on boot.

## 3. Flash Each Node Over USB
Flash once per board over USB to persist its unique `node_id` (`0..4`) into NVS:
```bash
chmod +x flash_node.sh
./flash_node.sh 0 /dev/ttyACM0
./flash_node.sh 1 /dev/ttyACM0
./flash_node.sh 2 /dev/ttyACM0
./flash_node.sh 3 /dev/ttyACM0
./flash_node.sh 4 /dev/ttyACM0
```

Check a node's boot log (to note its IP):
```bash
pio device monitor -p /dev/ttyACM0 -b 115200
```

## 4. Calibrate Real OV5640 Lenses (ChArUco)
Print the ChArUco board and calibrate each physical node into `calib/node_params.json`:
```bash
cd ..
source .venv/bin/activate
python calibrate_node.py --print-board
curl -X POST "http://<node_ip>:8081/mode?v=free"
python calibrate_node.py --live-udp --node-id 0
curl -X POST "http://<node_ip>:8081/mode?v=triggered"
```

## 5. Run the Live Pipeline
```bash
./run.sh
```
Open `http://127.0.0.1:8080`. The receiver automatically learns each node's LAN IP from incoming UDP frames, switches triggers from broadcast to unicast, and performs 1 fast selective retry for any lagging node.

## 6. Future Updates via Wi-Fi OTA
OTA builds omit `-DNODE_ID_EXPLICIT`, so every node keeps its NVS `node_id`:
```bash
cd firmware
./flash_node.sh --ota 192.168.1.42
```

## Hardware Notes
* **Power:** Use a solid 5 V supply or 18650 + buck/boost rated for ≥ 1 A peaks (Wi-Fi TX bursts + OV5640 can brown out weak USB hubs).
* **OV5640 Focus:** Fixed-focus lenses are ideal for multi-view calibration because intrinsics (`K`, `dist`) stay constant. If your modules include VCM autofocus, avoid triggering autofocus after calibration — focus drift shifts `fx/fy`.
* **Thermal:** Triggered mode keeps the sensor cool between captures; avoid prolonged 24/7 `free` streaming without airflow.
