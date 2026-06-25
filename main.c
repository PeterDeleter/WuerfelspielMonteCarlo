#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <omp.h>
#include "structs.h"

Transition transitions[1296];
uint64_t batch_size;
int reset;
uint64_t n_games;
uint64_t target_round;
uint64_t *local_wins;
uint64_t wins;
float std_err;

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

int stable_decimals(double ci95) {
    int d = 0;
    double e = ci95;

    while (e < 0.5 && d < 12) {
        d++;
        e *= 10.0;
    }
    return d;
}

void simulate_games(uint64_t n_games, uint64_t target_round){
    #pragma omp parallel
    {
        RNGState rngstate;
        uint64_t seed = time(NULL) + omp_get_thread_num() * 2654435761ULL;
        rngstate.local_s[0] = (uint32_t)splitmix(&seed);
        rngstate.local_s[1] = (uint32_t)splitmix(&seed);
        rngstate.index = 3;
        int tid = omp_get_thread_num();
        #pragma omp for schedule(dynamic, 1)
        for (uint64_t i = 0; i < n_games; i++){
            int state[4] = {0};
            for (int j = 0; j < target_round; j++){
                uint8_t *transition = transitions[next(rngstate.local_s) % 1296].transition;
                state[0] += transition[0];
                state[1] += transition[1];
                state[2] += transition[2];
                state[3] += transition[3];
                if (is_won(state)){
                    if (j == target_round - 1){
                        local_wins[tid] ++;
                    }
                    break;
                }
            }
        }
    }
    //float pct = ((float)wins / n_games) * 100;
    //printf("Round %i: %3f%%\n", target_round, pct);
}

int main()
{
    int num_threads = omp_get_max_threads();
    local_wins  = calloc(num_threads, sizeof(*local_wins));
    initialize_transitions();
    printf("Target Round: ");
    scanf("%llu", &target_round);
    //printf("Batch Size: ");
    //scanf("%llu", &batch_size);
    batch_size = 10000000;
    printf("Delete Previous State [0/1]: ");
    scanf("%i", &reset);
    if (reset){
        remove("state.bin");
    }
    FILE *current_state = fopen("state.bin", "rb");
    if (current_state == NULL){
        wins = 0;
        n_games = 0;
    }
    else{
        fread(&wins, sizeof(wins), 1, current_state);
        fread(&n_games, sizeof(n_games), 1, current_state);
        fclose(current_state);
    }
    while (1){
        double t0 = omp_get_wtime();
        simulate_games(batch_size, target_round);
        for (int i = 0; i < 16; i++){
            wins += local_wins[i];
            local_wins[i] = 0;
        }
        n_games += batch_size;
        remove("state.bin.tmp");
        FILE *temp_state = fopen("state.bin.tmp", "wb");
        fwrite(&wins, sizeof(wins), 1, temp_state);
        fwrite(&n_games, sizeof(n_games), 1, temp_state);
        fclose(temp_state);
        remove("state.bin");
        rename("state.bin.tmp", "state.bin");
        double t1 = omp_get_wtime();
        double p = wins / (double)n_games;
        double std_err = 3.291 * sqrt(p * (1.0 - p) / n_games) * 100.0;
        double pct = p * 100.0;
        //system("cls");
        int d = stable_decimals(std_err);
        int shown = d + 1;
        printf("Round %llu: %.*f%%\n", target_round, shown, pct, std_err);
        //printf("Round %i: %.5f%%\nstderr : %.5f\nTotal Wins: %llu\nTotal Games: %llu\n", target_round, pct, std_err, wins, n_games);
    }
    return 0;
}

// 185: 0.028783%
