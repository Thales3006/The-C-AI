#include "Image.h"

#include <stdio.h>

uint8_t Image_get_pixel(Image *self, int x, int y) {
    return self->data[x][y];  
}

void Image_print(Image *self) {
    for (uint32_t i = 0; i < IMAGE_SIZE; i++) {
        for (uint32_t j = 0; j < IMAGE_SIZE; j++) {
            printf("%3d", Image_get_pixel(self, i, j));
        }
        printf("\n");
    }
}
