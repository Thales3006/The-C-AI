#include "MLP.h"

#include <errno.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdio.h>
#include <assert.h>
#include <string.h>

#include "Vector.h"

int MLP_construct(MLP *self, size_t input_size, size_t layers_size[], size_t n_layers_size, RealFunc initialization, RealFunc activation){
    self->input_size = input_size;
    
    int error = Vector_construct(&self->layers, NULL, 0, n_layers_size, sizeof(LayerInstance));
    if (error) {
      return error;
    }

    for (size_t i = 0; i < n_layers_size; i++) {
        LayerInstance layer;
        LayerInstance_construct(&layer, input_size, layers_size[i], initialization, activation);
        input_size = layers_size[i];

        error = Vector_push(&self->layers, &layer);
        if (error) {
            return error;
        }
    }

    return 0;
}

void MLP_destruct(MLP *self) {
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance *layer = (LayerInstance*)Vector_get(&self->layers, i);
        LayerInstance_destruct(layer);
    }
}

void MLP_train(MLP *self, Vector images, Vector labels) {
  
}

int MLP_classify(MLP *self, Vector *input, Vector *output) {
    Vector activations;
    {
        int error = Vector_construct(&activations, input->data, input->length, input->capacity, input->element_size);
        if (error) {
            return error;
        }
    }
    Vector temp;
    
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance* layer = (LayerInstance*)Vector_get(&self->layers, i);
        LayerInstance_process_input(layer, &activations, output);
        memcpy(&temp, &activations, sizeof(Vector));
        memcpy(&activations, output, sizeof(Vector));
        memcpy(output, &temp, sizeof(Vector));
    }
    memcpy(&temp, &activations, sizeof(Vector));
    memcpy(&activations, output, sizeof(Vector));
    memcpy(output, &temp, sizeof(Vector));

    Vector_destruct(&activations);

    return 0;
}

size_t MLP_get_max_length(MLP *self) {
    size_t max_length = 0;
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance* layer = (LayerInstance*)Vector_get(&self->layers, i);
        if(max_length < layer->output_size) {
            max_length = layer->output_size;
        }
    }

    return max_length > self->input_size? max_length : self->input_size;
}

void MLP_print(MLP *self) {
    printf("MPL: =================\n");
    for (size_t i = 0; i < self->layers.length; i++) {
        printf("LayerInstance %d:\n", (int)i + 1);
        LayerInstance_print((LayerInstance*)Vector_get(&self->layers, i));
        printf("\n");
    }
}

int LayerInstance_construct(LayerInstance *self, size_t input_size, size_t output_size, RealFunc initialization, RealFunc activation_function){
    self->input_size = input_size;
    self->output_size = output_size;
    self->activation_function = activation_function;

    int error = 0;
    error = Vector_construct(&self->biases, NULL, output_size, output_size, sizeof(Real));
    if (error) {
      return error;
    }
    error = Vector_construct(&self->weights, NULL, input_size * output_size, input_size * output_size, sizeof(Real));
    if (error) {
      return error;
    }
    error = Vector_construct(&self->pre_activations, NULL, 0, self->output_size, sizeof(Real));
    if (error) {
      return error;
    }
    error = Vector_construct(&self->activations, NULL, 0, self->output_size, sizeof(Real));
    if (error) {
      return error;
    }

    for (size_t i = 0; i < self->output_size; i++) {
        Real value = initialization(0); 
        Vector_set(&self->biases, i, &value);

        for (size_t j = 0; j < self->input_size; j++) {
            value = initialization(0);
            Vector_set(&self->weights, i * self->input_size + j, &value);
        }
    }
    
    return 0;  
}

void LayerInstance_destruct(LayerInstance *self) {
    Vector_destruct(&self->biases);  
    Vector_destruct(&self->weights);  
    Vector_destruct(&self->pre_activations);  
    Vector_destruct(&self->activations);  
}

void LayerInstance_process_input(LayerInstance *self, Vector *input, Vector *output){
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

        const Real a = self->activation_function(z);

        Vector_push(&self->activations, (void*)&a);
        Vector_push(output, (void*)&a);   
    }
}

void LayerInstance_print(LayerInstance *self) {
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
