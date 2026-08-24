#pragma once

// Compatibility wrapper for the original evaluation-package header name.
// The authenticated current ABI lives in sobol.h.
#ifdef __cplusplus
extern "C" {
#endif
#include "sobol.h"
#ifdef __cplusplus
}
#endif

#define SOBOL_GAUSSIAN_BLOCK_SIZE SOBOL_BLOCK_SIZE
