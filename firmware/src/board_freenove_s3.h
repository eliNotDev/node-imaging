#pragma once

/* Freenove ESP32-S3 WROOM CAM (FNK0085 — N16R8) OV5640 Pinout */
#define CAM_PIN_PWDN    (-1)
#define CAM_PIN_RESET   (-1)
#define CAM_PIN_XCLK    15
#define CAM_PIN_SIOD    4
#define CAM_PIN_SIOC    5

#define CAM_PIN_D7      16  /* Y9 */
#define CAM_PIN_D6      17  /* Y8 */
#define CAM_PIN_D5      18  /* Y7 */
#define CAM_PIN_D4      12  /* Y6 */
#define CAM_PIN_D3      10  /* Y5 */
#define CAM_PIN_D2      8   /* Y4 */
#define CAM_PIN_D1      9   /* Y3 */
#define CAM_PIN_D0      11  /* Y2 */

#define CAM_PIN_VSYNC   6
#define CAM_PIN_HREF    7
#define CAM_PIN_PCLK    13

#define STATUS_LED_GPIO   2
#define RGB_LED_GPIO      48            /* Freenove ESP32-S3 WS2812 RGB LED */
#define BATT_ADC_CHANNEL  ADC_CHANNEL_0 /* GPIO 1 (ADC1_CH0), optional 2:1 divider */
