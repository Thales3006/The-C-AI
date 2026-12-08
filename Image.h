#pragma once

#include <stddef.h>
#include <stdint.h>

#include "Vector.h"
#include "ActivationFunction.h"

#define IMAGE_SIZE 28

typedef struct {
  Real data[IMAGE_SIZE][IMAGE_SIZE];
} Image;

Real Image_get_pixel(const Image *self, int x, int y);  

Vector Image_to_vector(const Image *self);

void Image_print(const Image *self);
