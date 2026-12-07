#include "Image.h"

#include "Vector.h"
#include <stdio.h>

#include "MLP.h"

uint8_t Image_get_pixel(const Image *self, int x, int y) {
    return self->data[x][y];  
}

Vector Image_to_vector(const Image *self) {
    Vector vector = Vector_construct(NULL, 0, IMAGE_SIZE * IMAGE_SIZE, sizeof(Real));

    for (uint32_t i = 0; i < IMAGE_SIZE; i++) {
        for (uint32_t j = 0; j < IMAGE_SIZE; j++) {
            Real value = (Real)Image_get_pixel(self, i, j) / 255;
            Vector_push(&vector, &value);
        }
    }

    return vector;
}

void Image_print(const Image *self) {
    for (uint32_t i = 0; i < IMAGE_SIZE; i++) {
        for (uint32_t j = 0; j < IMAGE_SIZE; j++) {
            printf("%3d", Image_get_pixel(self, i, j));
        }
        printf("\n");
    }
}
