#include "MLP.h"

#include <stdlib.h>
#include <stddef.h>
#include <stdio.h>
#include <assert.h>
#include <string.h>

#include "Vector.h"
#include "ActivationFunction.h"

MLP MLP_construct(size_t input_size, const Layer layers[], size_t n_layers, size_t epochs, Real step, Real (*initialization)()) {
    assert(n_layers > 0);
    
    MLP self;

    self.input_size = input_size;
    self.epochs = epochs;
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


void MLP_train(MLP *self, const Vector inputs, const Vector targets) {
    assert(self->input_size == inputs.element_size / sizeof(Real));
    assert(self->output_size == targets.element_size / sizeof(Real));
    assert(inputs.length == targets.length);

    Real loss = 0;
    for(size_t epoch = 0; epoch < self->epochs; epoch++) {
        for(size_t i = 0; i < inputs.length; i++) {
            const Real *input = Vector_get(&inputs, i);
            const Real *target = Vector_get(&targets, i);

            const Real individual_loss = MLP_apply_gradient(self, input, target);
            loss = individual_loss / inputs.length;
        }
        printf("Epoch %lu loss: %f\n", epoch, loss);
    }
}

Real MLP_individual_loss(const MLP *self, const Real *output, const Real* target) {
    Real sum = 0;
    for (size_t i = 0; i < self->output_size; i++) {
        sum += (output[i] - target[i]) * (output[i] - target[i]);
    }
    return sum;
}

Real MLP_apply_gradient(MLP *self, const Real *input, const Real *target) {
    Real output[self->output_size];
    MLP_classify_raw(self, input, output);
    LayerInstance *previous_layer;
    for (size_t l = self->layers.length; l-- > 0; ) {
        LayerInstance *layer = (LayerInstance*)Vector_get(&self->layers, l);

        for (size_t j = 0; j < layer->output_size; j++) {
            Real z = *(Real*)Vector_get(&layer->pre_activations, j);
            Real (*derivative)(Real) = ActivationFunctionDerivative_get(layer->activation_function);
            
            Real local_gradient;
            if (l == self->layers.length - 1) {
                Real a = *(Real*)Vector_get(&layer->activations, j);
                Real t = target[j];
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
                    a = input[k];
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
    return MLP_individual_loss(self, output, target);
}

static inline size_t odd(size_t x) {
    return x & 0x01; 
}

void MLP_classify_raw(MLP *self, const Real *input, Real *output) {
    const size_t length = MLP_get_max_length(self); 
    Real activations [length * 2];
    memcpy(activations, input, self->input_size * sizeof(Real));
    
    for (size_t i = 0; i < self->layers.length; i++) {
        LayerInstance* layer = (LayerInstance*)Vector_get(&self->layers, i);
        LayerInstance_process_input(layer, activations + length * odd(i), activations + length * !odd(i));
    }
    memcpy(output, activations + length * !odd(self->layers.length - 1), self->output_size * sizeof(Real));
}

Vector MLP_classify(MLP *self, const Vector input) {
    assert(input.length == self->input_size);
    assert(input.element_size == sizeof(Real));
    
    Vector output = Vector_construct(NULL, self->output_size, self->output_size, sizeof(Real));
    MLP_classify_raw(self, input.data, output.data);
    return output;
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

void LayerInstance_process_input(LayerInstance *self, const Real *input, Real *output) {
    Vector_clear(&self->pre_activations);
    Vector_clear(&self->activations);

    for (size_t i = 0; i < self->output_size; i++) {
        Real sum = 0;
        for (size_t j = 0; j < self->input_size; j++) {
            Real weight = *(Real*)Vector_get(&self->weights, i * self->input_size + j);
            Real input_value = input[j];            

            sum += weight * input_value;
        }
        Real bias = *(Real*)Vector_get(&self->biases, i);

        const Real z = sum + bias;
        Vector_push(&self->pre_activations, (void*)&z);

        const Real a = ActivationFunction_get(self->activation_function)(z);

        Vector_push(&self->activations, (void*)&a);
        output[i] = a;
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
