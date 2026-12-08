#include "MLP.h"

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdio.h>
#include <assert.h>
#include <string.h>

#include "Image.h" 
#include "Vector.h"
#include "ActivationFunction.h"

MLP MLP_construct(size_t input_size, const Layer layers[], size_t n_layers, Real step, Real (*initialization)()) {
    MLP self;

    self.input_size = input_size;
    self.step = step;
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
    Vector_destruct(&self->layers);
}


void MLP_train(MLP *self, const Vector images, const Vector labels) {
    Vector input = Image_to_vector((Image*)Vector_get(&images, 0));

    Real *data;
    switch (*(uint8_t*)Vector_get(&labels, 0)) {
        case 0:
            data = (Real[]){ 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            break;
        case 1:
            data = (Real[]){ 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
            break;
        case 2:
            data = (Real[]){ 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
            break;
        case 3:
            data = (Real[]){ 0, 0, 0, 1, 0, 0, 0, 0, 0, 0};
            break;
        case 4:
            data = (Real[]){ 0, 0, 0, 0, 1, 0, 0, 0, 0, 0};
            break;
        case 5:
            data = (Real[]){ 0, 0, 0, 0, 0, 1, 0, 0, 0, 0};
            break;
        case 6:
            data = (Real[]){ 0, 0, 0, 0, 0, 0, 1, 0, 0, 0};
            break;
        case 7:
            data = (Real[]){ 0, 0, 0, 0, 0, 0, 0, 1, 0, 0};
            break;
        case 8:
            data = (Real[]){ 0, 0, 0, 0, 0, 0, 0, 0, 1, 0};
            break;
        case 9:
            data = (Real[]){ 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
            break;
        default:
            data = (Real[]){ 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    }
    Vector target = Vector_construct(data, 10, 10, sizeof(Real));

    MLP_apply_gradient(self, input, target);

    Vector_destruct(&input);
    Vector_destruct(&target);
}

void MLP_apply_gradient(MLP *self, const Vector input, const Vector target) {
    assert(target.length == self->output_size);

    Vector output = MLP_classify(self, input);
    Vector_destruct(&output);
    // Loss funtion
    // Real sum = 0;
    // for (size_t i = 0; i < self->output_size; i++) {
    //     Real local_loss = (*(Real*)Vector_get(&output, i) - *(Real*)Vector_get(&target, i));
    //     sum += local_loss * local_loss;
    // }

    LayerInstance *previous_layer;
    for (size_t l = self->layers.length; l-- > 0; ) {
        LayerInstance *layer = (LayerInstance*)Vector_get(&self->layers, l);

        for (size_t j = 0; j < layer->output_size; j++) {
            Real z = *(Real*)Vector_get(&layer->pre_activations, j);
            Real (*derivative)(Real) = ActivationFunctionDerivative_get(layer->activation_function);
            
            Real local_gradient;
            if (l == self->layers.length - 1) {
                Real a = *(Real*)Vector_get(&layer->activations, j);
                Real t = *(Real*)Vector_get(&target, j);
                local_gradient = 2 * (a - t) * derivative(z);
            } else {
                Real gradient_sum = 0;
                for (size_t k = 0; k < previous_layer->output_size; k++) {
                    Real previous_gradient = *(Real*)Vector_get(&previous_layer->local_gradients, k);
                    Real previous_weight = *(Real*)Vector_get(&previous_layer->weights, k * previous_layer->input_size + j);
                    gradient_sum += previous_gradient * previous_weight;
                }
                local_gradient = gradient_sum * derivative(z);
            }
            Vector_set(&layer->local_gradients, j, (void*)&local_gradient);
        }
        previous_layer = layer;
    }

    for (size_t l = 0; l < self->layers.length; l++) {
        LayerInstance *layer = (LayerInstance*)Vector_get(&self->layers, l);

        for (size_t j = 0; j < layer->output_size; j++) {
            Real gradient = *(Real*)Vector_get(&layer->local_gradients, j);
            for (size_t k = 0; k < layer->input_size; k++) {
                Real a;
                if (l == 0) {
                    a = *(Real*)Vector_get(&input, k);
                } else {
                    a = *(Real*)Vector_get(&previous_layer->activations, k);
                }

                Real new_weight = *(Real*)Vector_get(&layer->weights, j * layer->input_size + k);
                new_weight -= (gradient * a) * self->step;

                Vector_set(&layer->weights, j * layer->input_size + k, (void*)&new_weight);
            }
            Real new_bias = *(Real*)Vector_get(&layer->biases, j);
            new_bias -= gradient * self->step;
            Vector_set(&layer->biases, j, (void*)&new_bias);
        }
        previous_layer = layer;
    }
}

Vector MLP_classify(MLP *self, const Vector input) {
    Vector activations1 = Vector_construct(input.data, input.length, input.capacity, input.element_size);
    Vector activations2 = Vector_construct(NULL, 0, input.capacity, input.element_size);
    Vector temp;
    
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance* layer = (LayerInstance*)Vector_get(&self->layers, i);
        LayerInstance_process_input(layer, activations1, &activations2);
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
    self.local_gradients = Vector_construct(NULL, self.output_size, self.output_size, sizeof(Real));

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
    Vector_destruct(&self->local_gradients);  
}

void LayerInstance_process_input(LayerInstance *self, const Vector input, Vector *output) {
    assert(input.length == self->input_size);

    Vector_clear(output);
    Vector_clear(&self->pre_activations);
    Vector_clear(&self->activations);

    for (size_t i = 0; i < self->output_size; i++) {
        Real sum = 0;
        for (size_t j = 0; j < self->input_size; j++) {
            Real weight = *(Real*)Vector_get(&self->weights, i * self->input_size + j);
            Real input_value = *(Real*)Vector_get(&input, j);            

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
