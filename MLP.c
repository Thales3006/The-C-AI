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
    self->initialization = initialization;
    self->activation = activation;
    
    int error = Vector_construct(&self->layers, NULL, 0, n_layers_size, sizeof(LayerInstance));
    if (error) {
      return error;
    }

    for (size_t i = 0; i < n_layers_size; i++) {
        LayerInstance layer;
        LayerInstance_construct(&layer, input_size, layers_size[i], self->initialization);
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

int MLP_classify(MLP *self, Vector *input) {
    Vector output;
    {
        int error = Vector_construct(&output, NULL, 0, MLP_get_max_length(self), sizeof(Real));
        if (error) {
            return error;
        }
    }
    Vector temp;
    
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance* layer = (LayerInstance*)Vector_get(&self->layers, i);
        LayerInstance_process_input(layer, input, &output, self->activation);
        memcpy(&temp, input, sizeof(Vector));
        memcpy(input, &output, sizeof(Vector));
        memcpy(&output, &temp, sizeof(Vector));
        Vector_clear(&output);
    }

    Vector_destruct(&output);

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

int LayerInstance_construct(LayerInstance *self, size_t input_size, size_t output_size, RealFunc initialization){
    self->input_size = input_size;
    self->output_size = output_size;

    int error = 0;
    error = Vector_construct(&self->biases, NULL, output_size, output_size, sizeof(Real));
    if (error) {
      return error;
    }
    error = Vector_construct(&self->weights, NULL, input_size * output_size, input_size * output_size, sizeof(Real));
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
}

void LayerInstance_process_input(LayerInstance *self, Vector *input, Vector *output, RealFunc activation){
    assert(input->length == self->input_size);

    for (size_t i = 0; i < self->output_size; i++) {
        Real sum = 0;
        for (size_t j = 0; j < self->input_size; j++) {
            Real weight = *(Real*)Vector_get(&self->weights, i * self->input_size + j);
            Real input_value = *(Real*)Vector_get(input, j);            

            sum += weight * input_value;
        }
        Real bias = *(Real*)Vector_get(&self->biases, i);

        Real result = activation(sum + bias);
        Vector_push(output, &result);   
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
