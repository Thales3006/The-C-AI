#include <stdint.h>

#include <stdio.h>
#include <math.h>
#include <stdlib.h>

#include "IDXFile.h"
#include "Vector.h"
#include "Image.h"
#include "MLP.h"

Real random_init() {
    return (Real)rand() / RAND_MAX * 5 - 2.5 ;
}

int main() {
    Vector train_images;
    {
        IDXFile *file = IDXFile_open("mnist/train-images.idx3-ubyte");
        train_images = Vector_construct(file->data, file->dimensions[0], file->dimensions[0], sizeof(Image));
        IDXFile_close(file);
    }

    Vector train_labels;
    {
        IDXFile *file = IDXFile_open("mnist/train-labels.idx1-ubyte");
        train_labels = Vector_construct(file->data, file->dimensions[0], file->dimensions[0], sizeof(uint8_t));
        IDXFile_close(file);
    }

    const int32_t index = 0;

    Image *image = (Image*)Vector_get(&train_images, index);
    Image_print(image);

    uint8_t label = *(uint8_t*)Vector_get(&train_labels, index);
    printf("Label: %d\n", label);


    MLP mlp = MLP_construct(
        IMAGE_SIZE * IMAGE_SIZE,
        (Layer[]){
            {
                .size = 4,
                .activation = Sigmoid,
            },
            {
                .size = 8,
                .activation = Sigmoid,
            },
            {
                .size = 8,
                .activation = Sigmoid,
            },
            {
                .size = 10,
                .activation = Sigmoid,
            }
        },
        4,
        0.01,
        random_init
    );

    MLP_print(&mlp);


    Vector input = Image_to_vector(image);
    Vector output = MLP_classify(&mlp, input);


    MLP_train(&mlp, train_images, train_images);
    
    MLP_print(&mlp);

    printf("[ ");
    for (size_t i = 0; i < output.length; i++) {
        printf("%f ", *(float*)Vector_get(&output, i));
    }
    printf("]");

    MLP_destruct(&mlp);
    Vector_destruct(&input);
    Vector_destruct(&output);
    Vector_destruct(&train_images);
    Vector_destruct(&train_labels);
}
