#pragma once

#include <math.h>

typedef float Real;

typedef enum {
    Sigmoid,
} ActivationFunction;

Real (*ActivationFunction_get(ActivationFunction self))(Real);
Real (*ActivationFunctionDerivative_get(ActivationFunction self))(Real);

Real sigmoid(Real x);
Real sigmoid_derivative(Real x);
