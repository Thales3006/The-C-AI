#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct {
    size_t length;
    size_t capacity;
    size_t element_size;
    void *data;
} Vector;

Vector Vector_construct(const void* data, size_t length, size_t capacity, size_t element_size);
void Vector_destruct(Vector *self);

void *Vector_get(const Vector *self, size_t index);
int Vector_set(Vector *self, size_t index, const void* data);

int Vector_push(Vector *self, const void* data);
void Vector_pop(Vector *self);

void Vector_clear(Vector *self);
