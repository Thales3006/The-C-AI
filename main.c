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

Real sigmoid(Real x) {
    return 1 / (1 + exp(-x));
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

    const int32_t index = 245;

    Image *image = (Image*)Vector_get(&train_images, index);
    Image_print(image);

    uint8_t label = *(uint8_t*)Vector_get(&train_labels, index);
    printf("Label: %d\n", label);

    Vector input = Image_to_vector(image);
    Vector output = Vector_construct(NULL, 0, 1, sizeof(Real));

    {
        MLP mlp = MLP_construct(
            IMAGE_SIZE * IMAGE_SIZE,
            (Layer[]){
                {
                    .size = 12,
                    .activation = sigmoid,
                },
                {
                    .size = 8,
                    .activation = sigmoid,
                },
                {
                    .size = 8,
                    .activation = sigmoid,
                },
                {
                    .size = 10,
                    .activation = sigmoid,
                }
            },
            4,
            random_init
        );

        //MLP_print(&mlp);
        MLP_classify(&mlp, &input, &output);
        
        MLP_destruct(&mlp);
    }

    printf("[ ");
    for (size_t i = 0; i < output.length; i++) {
        printf("%f ", *(float*)Vector_get(&output, i));
    }
    printf("]");

    Vector_destruct(&input);
    Vector_destruct(&output);
    Vector_destruct(&train_images);
    Vector_destruct(&train_labels);
}
