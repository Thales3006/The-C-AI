#pragma once

#include "Vector.h"
#include "Image.h"
#include "ActivationFunction.h"

typedef struct {
    Vector layers; 
    size_t input_size;
    size_t output_size;
    Real step;
} MLP;

typedef struct {
    size_t size;
    ActivationFunction activation;
} Layer;

MLP MLP_construct(size_t input_size, const Layer layers[], size_t n_layers, Real step, Real (*initialization)());
void MLP_destruct(MLP *self);

void MLP_train(MLP *self, const Vector images, const Vector labels);
Vector MLP_classify(MLP *self, const Vector input);

void MLP_apply_gradient(MLP *self, const Vector input, const Vector target);

size_t MLP_get_max_length(const MLP *self);

void MLP_print(const MLP *self);

typedef struct {
    size_t input_size;
    size_t output_size;

    Vector weights;
    Vector biases;
    Vector local_gradients;

    ActivationFunction activation_function;

    Vector pre_activations;
    Vector activations;
} LayerInstance;

LayerInstance LayerInstance_construct(Layer layer, size_t input_size, Real (*initialization)());
void LayerInstance_destruct(LayerInstance *self);

void LayerInstance_process_input(LayerInstance *self, const Vector input, Vector *output);

void LayerInstance_print(const LayerInstance *self);
