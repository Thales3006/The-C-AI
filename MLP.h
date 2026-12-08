#pragma once

#include "Vector.h"
#include "Image.h"
#include "ActivationFunction.h"

typedef struct {
    Vector layers; 
    size_t input_size;
    size_t output_size;
    Real step;
    size_t epochs;
} MLP;

typedef struct {
    size_t size;
    ActivationFunction activation;
} Layer;

MLP MLP_construct(size_t input_size, const Layer layers[], size_t n_layers, size_t epochs, Real step, Real (*initialization)());
void MLP_destruct(MLP *self);

void MLP_train(MLP *self, const Vector inputs, const Vector targets);
Vector MLP_classify(MLP *self, const Vector input);
void MLP_classify_raw(MLP *self, const Real *input, Real *output);

Real MLP_individual_loss(const MLP *self, const Real *output, const Real* target);
Real MLP_apply_gradient(MLP *self, const Real *input, const Real *target);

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

void LayerInstance_process_input(LayerInstance *self, const Real *input, Real *output);

void LayerInstance_print(const LayerInstance *self);
