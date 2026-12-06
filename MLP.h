#pragma once

#include "Vector.h"
#include "Image.h"

typedef float Real;
typedef Real (*RealFunc)(Real);
// R -> R
typedef struct {
    RealFunc initialization;
    RealFunc activation;
    Vector layers; 
} MLP;

int MLP_construct(MLP *self, size_t input_size, size_t layers_size[], size_t n_layers_size, RealFunc initialization, RealFunc activation);
void MLP_destruct(MLP *self);

void MLP_train(Vector images, Vector labels);
Real MLP_classify(const Image *const image);

size_t MLP_get_max_length(MLP *self);

void MLP_print(MLP *self);

typedef struct {
    size_t input_size;
    size_t output_size;

    Vector weights;
    Vector biases;
} Layer;

int Layer_construct(Layer *self, size_t input_size, size_t output_size, RealFunc initialization);
void Layer_destruct(Layer *self);

void Layer_print(Layer *self);
