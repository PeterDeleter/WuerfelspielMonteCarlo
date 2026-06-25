#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>
#include "structs.h"

Transition transitions[1296];
uint64_t n_games;
uint64_t max_depth;
uint64_t *wins;

static inline uint32_t rotl(const uint32_t x, int k) {
	return (x << k) | (x >> (32 - k));
}

static uint32_t s[2];

static inline uint32_t next(uint32_t *s) {
	const uint32_t s0 = s[0];
	uint32_t s1 = s[1];
	const uint32_t result = rotl(s0 * 0x9E3779BB, 5) * 5;

	s1 ^= s0;
	s[0] = rotl(s0, 26) ^ s1 ^ (s1 << 9); // a, b
	s[1] = rotl(s1, 13); // c

	return result;
}

uint64_t splitmix(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

uint32_t lemire_32(uint32_t s, uint32_t *seed){
    uint32_t x = next(seed);
    uint64_t m = (uint64_t)x * (uint64_t)s;
    uint32_t l = (uint32_t)m;
    if (l < s){
        uint32_t t = (-s) % s;
        while (l < t) {
            x = next(seed) ;
            m = (uint64_t)x * (uint64_t)s;
            l = (uint32_t)m;
        }
    }
    return m >> 32;
}

uint16_t lemire_16(uint16_t x, uint32_t *seed){
    uint16_t s = 1296;
    uint32_t m = (uint32_t)x * (uint32_t)s;
    uint16_t l = (uint16_t)m;
    if (l < s){
        uint16_t t = -s % s;
        while (l < t) {
            x = next(seed) ;
            m = (uint32_t)x * (uint32_t)s;
            l = (uint16_t)m;
        }
    }
    return m >> 16;
}

uint16_t get_rand(RNGState *state){
    if (state->index < 3){
        state->index += 1;
        return state->random_index[state->index - 1];
    }
    else if (state->index == 3){
        uint64_t r_64 = next(state->local_s) | (uint64_t)next(state->local_s) << 32;
        //printf("%i\n", UINT32_MAX - r_64);
        state->random_index[0] = lemire_16((r_64 >> 16) & 0xFFFF, state->local_s);
        state->random_index[1] = lemire_16((r_64 >> 32) & 0xFFFF, state->local_s);
        state->random_index[2] = lemire_16(r_64 >> 48, state->local_s);
        //printf("%i, %i, %i, %i\n", state->random_index[0], state->random_index[1], state->random_index[2], lemire_16(r_64 & 0xFFFF, state->local_s));
        state->index = 0;
        return lemire_16(r_64 & 0xFFFF, state->local_s);
    }
}

void initialize_transitions(){
    int m = 0;
    for (int i = 0; i < 6; i++){
        for (int j = 0; j < 6; j++){
            for (int k = 0; k < 6; k++){
                for (int l = 0; l < 6; l++){
                    transitions[m].transition[0] = i;
                    transitions[m].transition[1] = j;
                    transitions[m].transition[2] = k;
                    transitions[m].transition[3] = l;
                    m += 1;
                }
            }
        }
    }
}

static inline int is_won(int state[4]){
    if (state[0] == state[1]){
        return state[1] == state[2] || state[1] == state[3];
    }
    if (state[2] == state[3]){
        return state[0] == state[3] || state[1] == state[3];
    }
    return 0;
}

void simulate_games(uint64_t n_games, uint64_t max_depth){
    wins  = calloc(max_depth, sizeof(*wins));
    for (uint64_t i = 0; i < max_depth; i++){
        wins[i] = 0;
    }
    #pragma omp parallel
    {
        RNGState rngstate;
        uint64_t seed = time(NULL) + omp_get_thread_num() * 2654435761ULL;
        rngstate.local_s[0] = (uint32_t)splitmix(&seed);
        rngstate.local_s[1] = (uint32_t)splitmix(&seed);
        rngstate.index = 3;

        #pragma omp for schedule(dynamic, 1)
        for (uint64_t i = 0; i < n_games; i++){
            int state[4] = {0};
            for (int j = 0; j < max_depth; j++){
                uint8_t *transition = transitions[next(rngstate.local_s) % 1296].transition;
                state[0] += transition[0];
                state[1] += transition[1];
                state[2] += transition[2];
                state[3] += transition[3];
                if (is_won(state)){
                    wins[j] += 1;
                    break;
                }
            }
        }
    }
    float cum_pct = 0;
    float pct;
    for (int i = 0; i < max_depth; i++){
        pct = ((float)wins[i] / n_games) * 100;
        cum_pct += pct;
        printf("Round %i: %3f%%, %3f%%\n", i + 1, pct, cum_pct);
    }
}

void big_unit(uint64_t target, uint64_t games){
    uint64_t batch_size = 1000;
    uint64_t games_played = 0;
    int n_batches = 0;
    uint64_t target_wins = 0;
    float target_pct = 0;

    RNGState rngstate;
    uint64_t seed = time(NULL) + omp_get_thread_num() * 2654435761ULL;
    rngstate.local_s[0] = (uint32_t)splitmix(&seed);
    rngstate.local_s[1] = (uint32_t)splitmix(&seed);
    rngstate.index = 3;

    int loops = games / batch_size;
    printf("%llu / % llu = %i\n", games, batch_size, loops);
    for (int l = 0; l < loops; l++){
        n_batches += 1;
        games -= batch_size;
        int batch_wins = 0;
        for (int i = 0; i < batch_size; i++){
            int state[4] = {0};
            for (int j = 0; j < target; j++){
                uint8_t *transition = transitions[next(rngstate.local_s) % 1296].transition;
                state[0] += transition[0];
                state[1] += transition[1];
                state[2] += transition[2];
                state[3] += transition[3];
                if (is_won(state)){
                    if (i == (target - 1)){
                        target_wins += 1;
                    }
                    break;
                }
            }
        }
        games_played += batch_size;
        target_pct = ((float)target_wins / (batch_size * n_batches)) * 100;
        printf("Batch %i: Wins: %llu, Pct: %.2f%%\n", n_batches, target_wins, target_pct);
    }
    if (games > 0){
        for (int i = 0; i < games; i++){
            int state[4] = {0};
            for (int j = 0; j < target; j++){
                uint8_t *transition = transitions[next(rngstate.local_s) % 1296].transition;
                state[0] += transition[0];
                state[1] += transition[1];
                state[2] += transition[2];
                state[3] += transition[3];
                if (is_won(state)){
                    if (i == (target - 1)){
                        target_wins += 1;
                    }
                    break;
                }
            }
        }
        games_played += games;
        target_pct = ((float)target_wins / games_played) * 100;
        printf("Batch %i: %.2f%%\n", n_batches + 1, target_pct);
    }
}

int main()
{
    initialize_transitions();
    printf("Games: ");
    scanf("%llu", &n_games);
    printf("Depth: ");
    scanf("%llu", &max_depth);
    //printf("Confirm: %llu\n", n_games);
    double t0 = omp_get_wtime();
    simulate_games(n_games, max_depth);
    //big_unit(max_depth, n_games);
    double t1 = omp_get_wtime();
    printf("Total Time: %.2fs\n", t1 - t0);
    return 0;
}

// 185: 0.028783%
