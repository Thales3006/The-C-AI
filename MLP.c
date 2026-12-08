#include "MLP.h"

#include <errno.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdio.h>
#include <assert.h>
#include <string.h>

#include "Vector.h"
#include "ActivationFunction.h"

MLP MLP_construct(size_t input_size, const Layer layers[], size_t n_layers, Real (*initialization)()) {
    MLP self;

    self.input_size = input_size;
    self.layers = Vector_construct(NULL, 0, n_layers, sizeof(LayerInstance));

    for (size_t i = 0; i < n_layers; i++) {
        LayerInstance layer = LayerInstance_construct(layers[i], input_size, initialization);
        input_size = layers[i].size;

        Vector_push(&self.layers, &layer);
    }
    self.output_size = input_size;

    return self;
}

void MLP_destruct(MLP *self) {
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance *layer = (LayerInstance*)Vector_get(&self->layers, i);
        LayerInstance_destruct(layer);
    }
}


void MLP_train(MLP *self, const Vector images, const Vector labels) {
    
}

void MLP_gradient(MLP *self, const Image image, const Vector target) {
    assert(target.length == self->output_size);

    
    
}

Vector MLP_classify(MLP *self, const Vector *input) {
    Vector activations1 = Vector_construct(input->data, input->length, input->capacity, input->element_size);
    Vector activations2 = Vector_construct(NULL, 0, input->capacity, input->element_size);
    Vector temp;
    
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance* layer = (LayerInstance*)Vector_get(&self->layers, i);
        LayerInstance_process_input(layer, &activations1, &activations2);
        memcpy(&temp, &activations1, sizeof(Vector));
        memcpy(&activations1, &activations2, sizeof(Vector));
        memcpy(&activations2, &temp, sizeof(Vector));
    }
    Vector_destruct(&activations2);

    return activations1;
}

size_t MLP_get_max_length(const MLP *self) {
    size_t max_length = 0;
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance* layer = (LayerInstance*)Vector_get(&self->layers, i);
        if(max_length < layer->output_size) {
            max_length = layer->output_size;
        }
    }

    return max_length > self->input_size? max_length : self->input_size;
}

void MLP_print(const MLP *self) {
    printf("MPL: =================\n");
    for (size_t i = 0; i < self->layers.length; i++) {
        printf("LayerInstance %d:\n", (int)i + 1);
        LayerInstance_print((LayerInstance*)Vector_get(&self->layers, i));
        printf("\n");
    }
}

LayerInstance LayerInstance_construct(Layer layer, size_t input_size, Real (*initialization)()) {
    LayerInstance self;

    self.input_size = input_size;
    self.output_size = layer.size;
    self.activation_function = layer.activation;
    self.biases = Vector_construct(NULL, self.output_size, self.output_size, sizeof(Real));
    self.weights = Vector_construct(NULL, input_size * self.output_size, input_size * self.output_size, sizeof(Real));
    self.pre_activations = Vector_construct(NULL, 0, self.output_size, sizeof(Real));
    self.activations = Vector_construct(NULL, 0, self.output_size, sizeof(Real));

    for (size_t i = 0; i < self.output_size; i++) {
        Real value = initialization(); 
        Vector_set(&self.biases, i, &value);

        for (size_t j = 0; j < self.input_size; j++) {
            value = initialization();
            Vector_set(&self.weights, i * self.input_size + j, &value);
        }
    }
    
    return self;  
}

void LayerInstance_destruct(LayerInstance *self) {
    Vector_destruct(&self->biases);  
    Vector_destruct(&self->weights);  
    Vector_destruct(&self->pre_activations);  
    Vector_destruct(&self->activations);  
}

void LayerInstance_process_input(LayerInstance *self, const Vector *input, Vector *output) {
    assert(input->length == self->input_size);

    Vector_clear(output);
    Vector_clear(&self->pre_activations);
    Vector_clear(&self->activations);

    for (size_t i = 0; i < self->output_size; i++) {
        Real sum = 0;
        for (size_t j = 0; j < self->input_size; j++) {
            Real weight = *(Real*)Vector_get(&self->weights, i * self->input_size + j);
            Real input_value = *(Real*)Vector_get(input, j);            

            sum += weight * input_value;
        }
        Real bias = *(Real*)Vector_get(&self->biases, i);

        const Real z = sum + bias;
        Vector_push(&self->pre_activations, (void*)&z);

        const Real a = ActivationFunction_get(self->activation_function)(z);

        Vector_push(&self->activations, (void*)&a);
        Vector_push(output, (void*)&a);   
    }
}

void LayerInstance_print(const LayerInstance *self) {
    printf("Biases:\n");
    for (size_t i = 0; i < self->output_size; i++) {
        printf("%4.3f ", *(Real*)Vector_get(&self->biases, i));
    }

    printf("\nWeights:\n");
    for (size_t i = 0; i < self->output_size; i++) {
        for (size_t j = 0; j < self->input_size; j++) {
            printf("%4.3f ", *(Real*)Vector_get(&self->weights, i * self->input_size + j));
        }
        printf("\n");
    }
}
