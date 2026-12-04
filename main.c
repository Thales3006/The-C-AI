#include <stdint.h>

#include <stdio.h>

#include "IDXFile.h"
#include "Vector.h"
#include "Image.h"

int main() {
    Vector train_images;
    {
        IDXFile *file = IDXFile_open("mnist/train-images.idx3-ubyte");
        Vector_construct(&train_images, file->data, file->dimensions[0], file->dimensions[0], sizeof(Image));
        IDXFile_close(file);
    }

    Vector train_labels;
    {
        IDXFile *file = IDXFile_open("mnist/train-labels.idx1-ubyte");
        Vector_construct(&train_labels, file->data, file->dimensions[0], file->dimensions[0], sizeof(uint8_t));
        IDXFile_close(file);
    }

    const int32_t index = 245;

    Image *image = (Image*)Vector_get_index(&train_images, index);
    Image_print(image);

    uint8_t label = *(uint8_t*)Vector_get_index(&train_labels, index);
    printf("Label: %d\n", label);

    Vector_destruct(&train_images);
    Vector_destruct(&train_labels);
}
