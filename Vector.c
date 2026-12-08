#include "Vector.h"

#include <errno.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>

Vector Vector_construct(const void* data, size_t length, size_t capacity, size_t element_size) {
    assert(length <= capacity);
    assert(capacity > 0);

    Vector self;
    self.length = length;
    self.capacity = capacity;
    self.element_size = element_size;
    
    self.data = malloc(capacity * element_size); 
    if (!self.data) {
        fprintf(stderr, "Fatal error: %s\n", strerror(ENOMEM));
        exit(ENOMEM);
    }
    if(data) {
        memcpy(self.data, data, length * element_size);
    }

    return self;
}

void Vector_destruct(Vector *self) {
    free(self->data);
}

void *Vector_get(const Vector *self, size_t index) {
    if (index >= self->length) {
      return NULL;
    }

    return &((uint8_t*)self->data)[index * self->element_size];
}

int Vector_set(Vector *self, size_t index, const void* data) {
    if (index >= self->length) {
      return EINVAL;
    }

    void *dest = &((uint8_t*)self->data)[index * self->element_size];
    memcpy(dest, data, self->element_size);

    return 0;
}

int Vector_push(Vector *self, const void* data) {
    if (self->length >= self->capacity) {
        void *new_data = realloc(self->data, self->capacity * 2 * self->element_size);
        if (!new_data) {
            return ENOMEM;
        }
        self->data = new_data;
        self->capacity *= 2;
    }
    self->length++;
    Vector_set(self, self->length - 1, data);
    
    return 0;
}

void Vector_pop(Vector *self) {
    if (self->length == 0) {
        return;
    }
    self->length--;
}

void Vector_clear(Vector *self) {
    self->length = 0;
}
