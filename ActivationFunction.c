#include "ActivationFunction.h"

Real (*ActivationFunction_get(ActivationFunction self))(Real) {
  switch (self) {
      case Sigmoid:
          return sigmoid;
      default:
          return sigmoid;
    }
}

Real (*ActivationFunctionDerivative_get(ActivationFunction self))(Real) {
  switch (self) {
      case Sigmoid:
          return sigmoid_derivative;
      default:
          return sigmoid_derivative;
    }
}

Real sigmoid(Real x) {
    return 1 / (1 + exp(-x));
}

Real sigmoid_derivative(Real x) {
    return exp(-x) * (sigmoid(x) * sigmoid (x));
}
