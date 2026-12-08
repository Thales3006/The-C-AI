#include "Image.h"

#include <stdio.h>

Real Image_get_pixel(const Image *self, int x, int y) {
    return self->data[x][y];  
}

Vector Image_to_vector(const Image *self) {
    Vector vector = Vector_construct(NULL, 0, IMAGE_SIZE * IMAGE_SIZE, sizeof(Real));

    for (size_t i = 0; i < IMAGE_SIZE; i++) {
        for (size_t j = 0; j < IMAGE_SIZE; j++) {
            Real value = (Real)Image_get_pixel(self, i, j);
            Vector_push(&vector, &value);
        }
    }

    return vector;
}

void Image_print(const Image *self) {
    for (size_t i = 0; i < IMAGE_SIZE; i++) {
        for (size_t j = 0; j < IMAGE_SIZE; j++) {
            Real pixel = Image_get_pixel(self, i, j);
            if (pixel) {
            printf("%02d ", (uint8_t)(pixel * 100) % 100);
            } else {
                printf("   ");
            }
        }
        printf("\n");
    }
}
