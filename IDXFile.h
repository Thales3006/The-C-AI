#pragma once

#include <stdint.h>

typedef enum {
    IDX_unsigned_byte = 0x08,
    IDX_signed_byte = 0x09,
    IDX_short = 0x0B,
    IDX_int = 0x0C,
    IDX_float = 0x0D,
    IDX_double = 0x0E,
} IDXType;

uint8_t IDXType_size(IDXType type);

typedef struct {
    IDXType type;
    uint8_t dimension_size;
    uint32_t *dimensions;
    void *data;
} IDXFile;

IDXFile *IDXFile_open(const char *path);
void IDXFile_close(IDXFile *idx_file);
