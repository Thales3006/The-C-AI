#pragma once

#include <stddef.h>
#include <stdint.h>

#include "Vector.h"

#define IMAGE_SIZE 28

typedef struct {
  uint8_t data[IMAGE_SIZE][IMAGE_SIZE];
} Image;

uint8_t Image_get_pixel(Image *self, int x, int y);  

Vector Image_to_vector(Image *self);

void Image_print(Image *self);
