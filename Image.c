#include "Image.h"

#include "Vector.h"
#include <stdio.h>

#include "MLP.h"

uint8_t Image_get_pixel(Image *self, int x, int y) {
    return self->data[x][y];  
}

int Image_to_vector(Image *self, Vector *vector) {
    int error = Vector_construct(vector, NULL, 0, IMAGE_SIZE * IMAGE_SIZE, sizeof(Real));
    if (error) {
        return error;
    }

    for (uint32_t i = 0; i < IMAGE_SIZE; i++) {
        for (uint32_t j = 0; j < IMAGE_SIZE; j++) {
            Real value = (Real)Image_get_pixel(self, i, j) / 255;
            Vector_push(vector, &value);
        }
    }

    return 0;
}

void Image_print(Image *self) {
    for (uint32_t i = 0; i < IMAGE_SIZE; i++) {
        for (uint32_t j = 0; j < IMAGE_SIZE; j++) {
            printf("%3d", Image_get_pixel(self, i, j));
        }
        printf("\n");
    }
}
