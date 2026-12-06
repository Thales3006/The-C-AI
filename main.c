#include <stdint.h>

#include <stdio.h>
#include <math.h>
#include <stdlib.h>

#include "IDXFile.h"
#include "Vector.h"
#include "Image.h"
#include "MLP.h"

Real initialization(Real x) {
    return (Real)rand() / RAND_MAX * 100;
}

Real activation(Real x) {
    return 1 / (1 + exp(-x));
}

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

    Image *image = (Image*)Vector_get(&train_images, index);
    Image_print(image);

    uint8_t label = *(uint8_t*)Vector_get(&train_labels, index);
    printf("Label: %d\n", label);


    {
        MLP mlp;
        MLP_construct(&mlp, IMAGE_SIZE * IMAGE_SIZE, (size_t[]){3,4,2}, 3, initialization, activation);

        MLP_print(&mlp);
        
        MLP_destruct(&mlp);
    }

    Vector_destruct(&train_images);
    Vector_destruct(&train_labels);
}
