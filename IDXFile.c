#include "IDXFile.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static inline uint32_t invert_endianness(uint32_t number) {
    return ((0x000000FFu & number) << 24) |
           ((0x0000FF00u & number) << 8 ) |
           ((0x00FF0000u & number) >> 8 ) |
           ((0xFF000000u & number) >> 24);
}

uint8_t IDXType_size(IDXType type) {
    switch (type) {
        case IDX_unsigned_byte:
        case IDX_signed_byte:
            return 1;
        case IDX_short:
            return 2;
        case IDX_int:
        case IDX_float:
            return 4;
        case IDX_double:
            return 8;
        default:
            return 0;
    }
}

IDXFile *IDXFile_open(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        return NULL;
    }
    IDXFile *idx_file = malloc(sizeof(IDXFile));

    fseek(file, 2, SEEK_SET);

    uint8_t type;
    fread(&type, sizeof(uint8_t), 1, file);
    idx_file->type = type;
    fread(&idx_file->dimension_size, sizeof(uint8_t), 1, file);

    idx_file->dimensions = malloc(sizeof(uint32_t) * idx_file->dimension_size);
    fread(idx_file->dimensions, sizeof(uint32_t), idx_file->dimension_size, file);
    for (uint8_t i = 0; i < idx_file->dimension_size; i++) {
        idx_file->dimensions[i] = invert_endianness(idx_file->dimensions[i]);
    }

    {
        size_t data_size = 1;
        for (uint8_t i = 0; i < idx_file->dimension_size; i++) {
            data_size *= (size_t)idx_file->dimensions[i];
        }
        
        idx_file->data = malloc(IDXType_size(idx_file->type) * data_size);
        fread(idx_file->data, IDXType_size(idx_file->type), data_size, file);
    }
    
    fclose(file);
    return idx_file;
}

void IDXFile_close(IDXFile *idx_file) {
    if (idx_file->data) {
        free(idx_file->data);
    }
    free(idx_file->dimensions);
    free(idx_file);
}
