#pragma once

#include "Vector.h"
#include "Image.h"

typedef float Real;
typedef Real (*RealFunc)(Real);
// R -> R
typedef struct {
    Vector layers; 
    size_t input_size;
} MLP;

int MLP_construct(MLP *self, size_t input_size, size_t layers_size[], size_t n_layers_size, RealFunc initialization, RealFunc activation);
void MLP_destruct(MLP *self);

void MLP_train(MLP *self, Vector images, Vector labels);
int MLP_classify(MLP *self, Vector *input, Vector *output);

size_t MLP_get_max_length(MLP *self);

void MLP_print(MLP *self);

typedef struct {
    size_t input_size;
    size_t output_size;

    Vector weights;
    Vector biases;

    RealFunc activation_function;

    Vector pre_activations;
    Vector activations;
} LayerInstance;

int LayerInstance_construct(LayerInstance *self, size_t input_size, size_t output_size, RealFunc initialization, RealFunc activation_function);
void LayerInstance_destruct(LayerInstance *self);

void LayerInstance_process_input(LayerInstance *self, Vector *input, Vector *output);

void LayerInstance_print(LayerInstance *self);
