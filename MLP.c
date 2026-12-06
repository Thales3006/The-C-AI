#include "MLP.h"

#include <stddef.h>
#include <stdio.h>

#include "Image.h"
#include "Vector.h"

int MLP_construct(MLP *self, size_t input_size, size_t layers_size[], size_t n_layers_size, RealFunc initialization, RealFunc activation){
    self->initialization = initialization;
    self->activation = activation;
    
    int error = Vector_construct(&self->layers, NULL, 0, n_layers_size, sizeof(Layer));
    if (error) {
      return error;
    }

    for(size_t i = 0; i < n_layers_size; i++) {
        Layer layer;
        Layer_construct(&layer, input_size, layers_size[i], self->initialization);
        input_size = layers_size[i];

        error = Vector_push(&self->layers, &layer);
        if (error) {
            return error;
        }

    }

    return 0;
}

void MLP_destruct(MLP *self) {
    for(size_t i = 0; i < self->layers.length; i++) {
        Layer *layer = (Layer*)Vector_get(&self->layers, i);
        Layer_destruct(layer);
    }
  
}

void MLP_train(Vector images, Vector labels) {
  
}

Real MLP_classify(const Image *const image) {
    return 0;
}

size_t MLP_get_max_length(MLP *self) {
    size_t max_length = 0;
    for(size_t i = 0; i < self->layers.length; i++) {
        Layer* layer = (Layer*)Vector_get(&self->layers, i);
        if(max_length < layer->output_size) {
            max_length = layer->output_size;
        }
    }
    return max_length;
}

void MLP_print(MLP *self) {
    printf("MPL: =================\n");
    for(size_t i = 0; i < self->layers.length; i++) {
        printf("Layer %d:\n", (int)i + 1);
        Layer_print((Layer*)Vector_get(&self->layers, i));
        printf("\n");
    }
}

int Layer_construct(Layer *self, size_t input_size, size_t output_size, RealFunc initialization){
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

    // Populate layer
    for(size_t i = 0; i < self->output_size; i++) {
        Real value = initialization(0); 
        Vector_set(&self->biases, i, &value);

        for(size_t j = 0; j < self->input_size; j++) {
            value = initialization(0);
            Vector_set(&self->weights, i * self->input_size + j, &value);
        }
    }
    
    return 0;  
}

void Layer_destruct(Layer *self) {
    Vector_destruct(&self->biases);  
    Vector_destruct(&self->weights);  
}

void Layer_print(Layer *self) {
    printf("Biases:\n");
    for(size_t i = 0; i < self->output_size; i++) {
        printf("%4.3f ", *(Real*)Vector_get(&self->biases, i));
    }

    printf("\nWeights:\n");
    for(size_t i = 0; i < self->output_size; i++) {
        for(size_t j = 0; j < self->input_size; j++) {
            printf("%4.3f ", *(Real*)Vector_get(&self->weights, i * self->input_size + j));
        }
        printf("\n");
    }
}
