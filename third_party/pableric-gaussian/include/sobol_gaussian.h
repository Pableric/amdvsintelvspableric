#ifndef SOBOL_GAUSSIAN_H
#define SOBOL_GAUSSIAN_H

#include <stdint.h>

#define SOBOL_GAUSSIAN_BLOCK_SIZE 8192u

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Generate dimension-1 Sobol Gaussian values.
 *
 * output must point to writable storage for:
 *     num_blocks * SOBOL_GAUSSIAN_BLOCK_SIZE floats
 *
 * The output order is the generator's native SIMD order.
 *
 * Returns 0 on success, -1 for invalid arguments.
 */
int generate_sobol(float* output, uint64_t num_blocks);

#ifdef __cplusplus
}
#endif

#endif
