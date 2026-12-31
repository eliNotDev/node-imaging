#pragma once

#include <stdbool.h>
#include "esp_camera.h"
#include "esp_err.h"

esp_err_t camera_ctrl_init(void);
camera_fb_t *camera_ctrl_capture(void);
void camera_ctrl_return(camera_fb_t *fb);
void camera_ctrl_set_exposure_lock(bool locked);
bool camera_ctrl_is_exposure_locked(void);
