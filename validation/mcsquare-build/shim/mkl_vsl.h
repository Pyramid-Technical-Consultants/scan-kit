/* Minimal MKL VSL RNG shim for building MCsquare with clang/gcc.
 * Implements only what MCsquare uses: stream creation plus uniform and
 * Gaussian sampling in float and double. RNG is splitmix64-seeded xorshift128+
 * with Box-Muller for Gaussians — statistically correct, which is all golden
 * validation needs (comparisons are dose-distribution statistics, gamma-index,
 * never event-by-event sequences). */
#ifndef MKL_VSL_SHIM_H
#define MKL_VSL_SHIM_H

#include <stdint.h>
#include <math.h>
#include <stdlib.h>

typedef struct {
    uint64_t s[2];
    double spare;
    int has_spare;
} VSLStreamStateShim;

typedef VSLStreamStateShim* VSLStreamStatePtr;

#define VSL_BRNG_MCG59 1
#define VSL_RNG_METHOD_GAUSSIAN_BOXMULLER 0
#define VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2 1
#define VSL_RNG_METHOD_UNIFORM_STD 0

static inline uint64_t shim_next_u64(VSLStreamStatePtr st) {
    uint64_t x = st->s[0];
    uint64_t const y = st->s[1];
    st->s[0] = y;
    x ^= x << 23;
    st->s[1] = x ^ y ^ (x >> 17) ^ (y >> 26);
    return st->s[1] + y;
}

/* uniform double in [0,1) */
static inline double shim_udouble(VSLStreamStatePtr st) {
    return (shim_next_u64(st) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int vslNewStream(VSLStreamStatePtr* out, int brng, unsigned int seed) {
    (void)brng;
    VSLStreamStateShim* st = (VSLStreamStateShim*)malloc(sizeof(VSLStreamStateShim));
    if (!st) return 1;
    /* splitmix64 to fill the state — never all-zero */
    uint64_t z = seed + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    st->s[0] = z ^ (z >> 31);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    st->s[1] = z ^ (z >> 31);
    if (st->s[0] == 0 && st->s[1] == 0) st->s[0] = 1;
    st->has_spare = 0;
    *out = st;
    return 0;
}

static inline int vslDeleteStream(VSLStreamStatePtr* st) {
    free(*st);
    *st = 0;
    return 0;
}

static inline int vdRngUniform(int method, VSLStreamStatePtr st, int n, double* out, double a, double b) {
    (void)method;
    for (int i = 0; i < n; i++) out[i] = a + (b - a) * shim_udouble(st);
    return 0;
}

static inline int vsRngUniform(int method, VSLStreamStatePtr st, int n, float* out, float a, float b) {
    (void)method;
    for (int i = 0; i < n; i++) out[i] = a + (b - a) * (float)shim_udouble(st);
    return 0;
}

static inline double shim_gauss(VSLStreamStatePtr st) {
    if (st->has_spare) {
        st->has_spare = 0;
        return st->spare;
    }
    double u, v, s;
    do {
        u = 2.0 * shim_udouble(st) - 1.0;
        v = 2.0 * shim_udouble(st) - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    double mul = sqrt(-2.0 * log(s) / s);
    st->spare = v * mul;
    st->has_spare = 1;
    return u * mul;
}

static inline int vdRngGaussian(int method, VSLStreamStatePtr st, int n, double* out, double mean, double sigma) {
    (void)method;
    for (int i = 0; i < n; i++) out[i] = mean + sigma * shim_gauss(st);
    return 0;
}

static inline int vsRngGaussian(int method, VSLStreamStatePtr st, int n, float* out, float mean, float sigma) {
    (void)method;
    for (int i = 0; i < n; i++) out[i] = mean + sigma * (float)shim_gauss(st);
    return 0;
}

static inline void vsFloor(int n, const float* a, float* y) {
    for (int i = 0; i < n; i++) y[i] = floorf(a[i]);
}
static inline void vdFloor(int n, const double* a, double* y) {
    for (int i = 0; i < n; i++) y[i] = floor(a[i]);
}

#endif
