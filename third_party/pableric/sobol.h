#ifndef SOBOL_H
#define SOBOL_H

#include <stdint.h>

#define SOBOL_BLOCK_SIZE 8192
#define SOBOL_MAX_DIMS 32

/**
 * Generate Sobol quasi-random sequence for a single dimension.
 *
 * @param output    Caller-allocated buffer, must hold num_blocks * SOBOL_BLOCK_SIZE floats
 * @param num_blocks Number of blocks to generate (must be > 0)
 * @param dim       Dimension (1 to SOBOL_MAX_DIMS inclusive)
 * @return          0 on success, -1 on invalid arguments
 */
int generate_sobol(float* output, uint64_t num_blocks, uint32_t dim);

#endif
