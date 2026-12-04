#include "Vector.h"

#include <errno.h>
#include <string.h>
#include <stdlib.h>

int Vector_construct(Vector *self, const void* data, size_t length, size_t capacity, size_t element_size) {
    if (length > capacity) {
        return EINVAL;
    }
    
    self->length = length;
    self->capacity = capacity;
    self->element_size = element_size;
    
    self->data = malloc(capacity * element_size); 
    if (!self->data) {
        return ENOMEM;
    }
    memcpy(self->data, data, length * element_size);

    return 0;
}

void Vector_destruct(Vector *self) {
    free(self->data);
}

void *Vector_get_index(Vector *self, size_t index) {
    if (index >= self->length) {
      return NULL;
    }

    return &((uint8_t*)self->data)[index * self->element_size];
}

