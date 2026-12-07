#pragma once

#include "Vector.h"
#include "Image.h"

typedef float Real;
typedef Real (*RealFunc)(Real);

typedef struct {
    Vector layers; 
    size_t input_size;
} MLP;

MLP MLP_construct(size_t input_size, const size_t layers_size[], size_t n_layers_size, RealFunc initialization, RealFunc activation);
void MLP_destruct(MLP *self);

void MLP_train(MLP *self, const Vector images, const Vector labels);
int MLP_classify(MLP *self, const Vector *input, Vector *output);

size_t MLP_get_max_length(const MLP *self);

void MLP_print(const MLP *self);

typedef struct {
    size_t input_size;
    size_t output_size;

    Vector weights;
    Vector biases;

    RealFunc activation_function;

    Vector pre_activations;
    Vector activations;
} LayerInstance;

LayerInstance LayerInstance_construct(size_t input_size, size_t output_size, RealFunc initialization, RealFunc activation_function);
void LayerInstance_destruct(LayerInstance *self);

void LayerInstance_process_input(LayerInstance *self, const Vector *input, Vector *output);

void LayerInstance_print(const LayerInstance *self);
