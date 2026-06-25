#ifndef STRUCTS_H_INCLUDED
#define STRUCTS_H_INCLUDED

typedef struct{
    uint8_t transition[4];
} Transition;

typedef struct{
    uint32_t local_s[2];
    uint16_t random_index[4];
    uint8_t index;
} RNGState;

#endif // STRUCTS_H_INCLUDED
