#include <stdint.h>

#include <stdio.h>
#include <math.h>
#include <stdlib.h>

#include "IDXFile.h"
#include "Vector.h"
#include "Image.h"
#include "MLP.h"

#define OUTPUT_SIZE 10

const Real label_data[OUTPUT_SIZE][OUTPUT_SIZE] = {
    { 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { 0, 0, 0, 1, 0, 0, 0, 0, 0, 0 },
    { 0, 0, 0, 0, 1, 0, 0, 0, 0, 0 },
    { 0, 0, 0, 0, 0, 1, 0, 0, 0, 0 },
    { 0, 0, 0, 0, 0, 0, 1, 0, 0, 0 },
    { 0, 0, 0, 0, 0, 0, 0, 1, 0, 0 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 1, 0 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 },
};

Real random_init() {
    return (Real)rand() / RAND_MAX * 5 - 2.5 ;
}

int main() {
    Vector train_images;
    {
        IDXFile *file = IDXFile_open("mnist/train-images.idx3-ubyte");
        if (!file) {
            return -1;
        }
        train_images = Vector_construct(NULL, file->dimensions[0], file->dimensions[0], sizeof(Real) * IMAGE_SIZE * IMAGE_SIZE);
        for (size_t i = 0; i < IMAGE_SIZE * IMAGE_SIZE * train_images.length; i++) {
            Real value = ((uint8_t*)file->data)[i] / 255.0;
            ((Real*)train_images.data)[i] = value;
        }
        IDXFile_close(file);
    }

    Vector train_labels;
    {
        IDXFile *file = IDXFile_open("mnist/train-labels.idx1-ubyte");
        if (!file) {
            return -1;
        }
        train_labels = Vector_construct(NULL, file->dimensions[0], file->dimensions[0], sizeof(Real[OUTPUT_SIZE]));
        for (size_t i = 0; i < train_labels.length; i++) {
            Vector_set(&train_labels, i, label_data[((uint8_t*)file->data)[i]]);
        }
        IDXFile_close(file);
    }

    MLP mlp = MLP_construct(
        IMAGE_SIZE * IMAGE_SIZE,
        (Layer[]){
            {
                .size = 10,
                .activation = Sigmoid,
            },
            {
                .size = 16,
                .activation = Sigmoid,
            },
            {
                .size = 12,
                .activation = Sigmoid,
            },
            {
                .size = OUTPUT_SIZE,
                .activation = Sigmoid,
            }
        },
        4,
        3,
        0.1,
        random_init
    );

    MLP_train(&mlp, train_images, train_labels);


    {
        const int32_t index = 0;

        Image *image = (Image*)Vector_get(&train_images, index);
        Image_print(image);

        Real *label = (Real*)Vector_get(&train_labels, index);
        printf("Label: ");
        printf("[ ");
        for (size_t i = 0; i < mlp.output_size; i++) {
            printf("%f ", label[i]);
        }
        printf("]\n");

        Vector input = Image_to_vector(image);
        Vector output = MLP_classify(&mlp, input);
        printf("       ");
        printf("[ ");
        for (size_t i = 0; i < output.length; i++) {
            printf("%f ", *(Real*)Vector_get(&output, i));
        }
        printf("]\n");
    
        Vector_destruct(&input);
        Vector_destruct(&output);
    }


    MLP_destruct(&mlp);
    Vector_destruct(&train_images);
    Vector_destruct(&train_labels);
}
