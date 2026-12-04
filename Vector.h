#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct {
    size_t length;
    size_t capacity;
    size_t element_size;
    void *data;
} Vector;

int Vector_construct(Vector *self, const void* data, size_t length, size_t capacity, size_t element_size);
void Vector_destruct(Vector *self);
void *Vector_get_index(Vector *self, size_t index);

