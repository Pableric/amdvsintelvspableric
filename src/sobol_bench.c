#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(USE_MKL)
#include <mkl_vsl.h>
#elif defined(USE_OPENRNG)
#include <openrng.h>
#elif defined(USE_AOCL)
#include <rng.h>
#elif defined(USE_PABLERIC)
#include <sobol.h>
#elif defined(USE_NAG)
#include <nag.h>
#include <nagg05.h>
#else
#error "Compile with USE_MKL, USE_OPENRNG, USE_AOCL, USE_PABLERIC, or USE_NAG"
#endif

enum { DEFAULT_TRIALS = 5 };

typedef struct {
    uint64_t target;
    uint64_t points;
} benchmark_size;

/*
 * Pableric emits fixed blocks of 8,192 f32 values. Use the nearest complete
 * block to each requested target, and give every backend the same workload.
 */
static const benchmark_size full_sizes[] = {
    {UINT64_C(65536),     UINT64_C(65536)},
    {UINT64_C(131072),    UINT64_C(131072)},
    {UINT64_C(1000000),   UINT64_C(999424)},
    {UINT64_C(10000000),  UINT64_C(10002432)},
    {UINT64_C(100000000), UINT64_C(99999744)},
};

static const benchmark_size quick_sizes[] = {
    {UINT64_C(65536),   UINT64_C(65536)},
    {UINT64_C(131072),  UINT64_C(131072)},
    {UINT64_C(1000000), UINT64_C(999424)},
};

static volatile double result_sink;

static double now_seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static int compare_doubles(const void *lhs, const void *rhs)
{
    const double a = *(const double *)lhs;
    const double b = *(const double *)rhs;
    return (a > b) - (a < b);
}

static void *allocate_buffer(size_t bytes)
{
    void *buffer = NULL;
    const int error = posix_memalign(&buffer, 64, bytes);
    if (error != 0) {
        errno = error;
        perror("posix_memalign");
        exit(EXIT_FAILURE);
    }

    /* Commit every output page before timing so page faults are not charged to a vendor. */
    memset(buffer, 0, bytes);
    return buffer;
}

#if defined(USE_MKL)

#define VENDOR_NAME "Intel-oneMKL"
#define VENDOR_HAS_F32 1
#define VENDOR_HAS_F64 1

typedef struct {
    VSLStreamStatePtr state;
} sobol_stream;

static int stream_create(sobol_stream *stream, int precision)
{
    (void)precision;
    stream->state = NULL;
    return vslNewStream(&stream->state, VSL_BRNG_SOBOL, 1);
}

static int stream_generate_f32(sobol_stream *stream, uint64_t count, float *output)
{
    return vsRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream->state,
                        (MKL_INT)count, output, 0.0f, 1.0f);
}

static int stream_generate_f64(sobol_stream *stream, uint64_t count, double *output)
{
    return vdRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream->state,
                        (MKL_INT)count, output, 0.0, 1.0);
}

static int stream_destroy(sobol_stream *stream)
{
    return vslDeleteStream(&stream->state);
}

#elif defined(USE_OPENRNG)

#define VENDOR_NAME "AMD-OpenRNG-5.3.2"
#define VENDOR_HAS_F32 1
#define VENDOR_HAS_F64 1

typedef struct {
    VSLStreamStatePtr state;
} sobol_stream;

static int stream_create(sobol_stream *stream, int precision)
{
    (void)precision;
    stream->state = NULL;
    return vslNewStream(&stream->state, VSL_BRNG_SOBOL, 1);
}

static int stream_generate_f32(sobol_stream *stream, uint64_t count, float *output)
{
    return vsRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream->state,
                        (openrng_int_t)count, output, 0.0f, 1.0f);
}

static int stream_generate_f64(sobol_stream *stream, uint64_t count, double *output)
{
    return vdRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream->state,
                        (openrng_int_t)count, output, 0.0, 1.0);
}

static int stream_destroy(sobol_stream *stream)
{
    return vslDeleteStream(&stream->state);
}

#elif defined(USE_AOCL)

#define VENDOR_NAME "AMD-AOCL-legacy-5.3.0"
#define VENDOR_HAS_F32 1
#define VENDOR_HAS_F64 1
#define AOCL_SOBOL_GENID 7

typedef struct {
    rng_int_t *state;
    int precision;
} sobol_stream;

static int stream_create(sobol_stream *stream, int precision)
{
    rng_int_t genid = AOCL_SOBOL_GENID;
    rng_int_t subid = 0;
    rng_int_t dimension[1] = {1};
    rng_int_t ldimension = 1;
    rng_int_t lstate = -1;
    rng_int_t info = 0;

    stream->state = NULL;
    stream->precision = precision;

    if (precision == 32) {
        srandinitialize(genid, subid, dimension, &ldimension, NULL, &lstate, &info);
    } else {
        drandinitialize(genid, subid, dimension, &ldimension, NULL, &lstate, &info);
    }
    if (info < 0 || lstate <= 0) {
        return (int)(info != 0 ? info : -1);
    }

    stream->state = malloc((size_t)lstate * sizeof(*stream->state));
    if (stream->state == NULL) {
        return -1;
    }

    ldimension = 1;
    info = 0;
    if (precision == 32) {
        srandinitialize(genid, subid, dimension, &ldimension,
                        stream->state, &lstate, &info);
    } else {
        drandinitialize(genid, subid, dimension, &ldimension,
                        stream->state, &lstate, &info);
    }
    return (int)info;
}

static int stream_generate_f32(sobol_stream *stream, uint64_t count, float *output)
{
    rng_int_t info = 0;
    sranduniform((rng_int_t)count, 0.0f, 1.0f, stream->state, output, &info);
    return (int)info;
}

static int stream_generate_f64(sobol_stream *stream, uint64_t count, double *output)
{
    rng_int_t info = 0;
    dranduniform((rng_int_t)count, 0.0, 1.0, stream->state, output, &info);
    return (int)info;
}

static int stream_destroy(sobol_stream *stream)
{
    free(stream->state);
    stream->state = NULL;
    return 0;
}

#elif defined(USE_PABLERIC)

#define VENDOR_NAME "Pableric-block"
#define VENDOR_HAS_F32 1
#define VENDOR_HAS_F64 0

typedef struct {
    int unused;
} sobol_stream;

static int stream_create(sobol_stream *stream, int precision)
{
    stream->unused = 0;
    return precision == 32 ? 0 : -1;
}

static int stream_generate_f32(sobol_stream *stream, uint64_t count, float *output)
{
    (void)stream;
    if (count == 0 || (count % SOBOL_BLOCK_SIZE) != 0) {
        return -1;
    }
    return generate_sobol(output, count / SOBOL_BLOCK_SIZE, 1);
}

static int stream_generate_f64(sobol_stream *stream, uint64_t count, double *output)
{
    (void)stream;
    (void)count;
    (void)output;
    return -1;
}

static int stream_destroy(sobol_stream *stream)
{
    (void)stream;
    return 0;
}

#elif defined(USE_NAG)

#define VENDOR_NAME "NAG"
#define VENDOR_HAS_F32 0
#define VENDOR_HAS_F64 1

enum { NAG_SOBOL_IREF_LENGTH = 39 };

typedef struct {
    Integer iref[NAG_SOBOL_IREF_LENGTH];
    NagError fail;
} sobol_stream;

static int stream_create(sobol_stream *stream, int precision)
{
    if (precision != 64) {
        return -1;
    }

    INIT_FAIL(stream->fail);
    nag_quasi_init(Nag_QuasiRandom_Sobol, 1, stream->iref,
                   NAG_SOBOL_IREF_LENGTH, 0, &stream->fail);
    return (int)stream->fail.code;
}

static int stream_generate_f32(sobol_stream *stream, uint64_t count, float *output)
{
    (void)stream;
    (void)count;
    (void)output;
    return -1;
}

static int stream_generate_f64(sobol_stream *stream, uint64_t count, double *output)
{
    nag_quasi_rand_uniform(Nag_RowMajor, (Integer)count, output, 1,
                           stream->iref, &stream->fail);
    return (int)stream->fail.code;
}

static int stream_destroy(sobol_stream *stream)
{
    (void)stream;
    return 0;
}

#endif

static int validate_f32(const float *values, uint64_t count)
{
    const float a = values[0];
    const float b = values[count / 2];
    const float c = values[count - 1];
    result_sink += (double)a + (double)b + (double)c;
    return isfinite(a) && isfinite(b) && isfinite(c) &&
           a >= 0.0f && a <= 1.0f && b >= 0.0f && b <= 1.0f &&
           c >= 0.0f && c <= 1.0f;
}

static int validate_f64(const double *values, uint64_t count)
{
    const double a = values[0];
    const double b = values[count / 2];
    const double c = values[count - 1];
    result_sink += a + b + c;
    return isfinite(a) && isfinite(b) && isfinite(c) &&
           a >= 0.0 && a <= 1.0 && b >= 0.0 && b <= 1.0 &&
           c >= 0.0 && c <= 1.0;
}

static int run_case(int precision, uint64_t target, uint64_t count,
                    int trials, void *buffer)
{
    sobol_stream stream;
    double *times = malloc((size_t)trials * sizeof(*times));
    int status;

    if (times == NULL) {
        perror("malloc");
        return -1;
    }

    status = stream_create(&stream, precision);
    if (status != 0) {
        fprintf(stderr, "%s Sobol stream creation failed: %d\n", VENDOR_NAME, status);
        free(times);
        return status;
    }

    /* One untimed generation warms code paths and library dispatch. */
    if (precision == 32) {
        status = stream_generate_f32(&stream, count, buffer);
    } else {
        status = stream_generate_f64(&stream, count, buffer);
    }
    if (status != 0) {
        fprintf(stderr, "%s f%d warm-up failed at %" PRIu64 ": %d\n",
                VENDOR_NAME, precision, count, status);
        stream_destroy(&stream);
        free(times);
        return status;
    }

    for (int trial = 0; trial < trials; ++trial) {
        const double begin = now_seconds();
        if (precision == 32) {
            status = stream_generate_f32(&stream, count, buffer);
        } else {
            status = stream_generate_f64(&stream, count, buffer);
        }
        const double end = now_seconds();

        if (status != 0) {
            fprintf(stderr, "%s f%d generation failed at %" PRIu64 ": %d\n",
                    VENDOR_NAME, precision, count, status);
            stream_destroy(&stream);
            free(times);
            return status;
        }
        times[trial] = end - begin;
    }

    if ((precision == 32 && !validate_f32(buffer, count)) ||
        (precision == 64 && !validate_f64(buffer, count))) {
        fprintf(stderr, "%s f%d produced an invalid sampled value\n",
                VENDOR_NAME, precision);
        stream_destroy(&stream);
        free(times);
        return -1;
    }

    status = stream_destroy(&stream);
    if (status != 0) {
        fprintf(stderr, "%s stream destruction failed: %d\n", VENDOR_NAME, status);
        free(times);
        return status;
    }

    qsort(times, (size_t)trials, sizeof(*times), compare_doubles);
    const double median = times[trials / 2];
    const double best = times[0];
    const double gpoints_per_second = (double)count / median / 1.0e9;
    const double gb_per_second = (double)count * (precision / 8) / median / 1.0e9;

    printf("%s,f%d,1,%" PRIu64 ",%" PRIu64 ",%.9f,%.9f,%.6f,%.6f\n",
           VENDOR_NAME, precision, target, count, median, best,
           gpoints_per_second, gb_per_second);
    fflush(stdout);
    free(times);
    return 0;
}

static void usage(const char *program)
{
    fprintf(stderr,
            "Usage: %s [--trials N] [--quick] [--no-header]\n"
            "  Default counts: 65536, 131072, 1M, 10M, 100M points\n"
            "  --quick stops after 1M points (useful for build checks)\n",
            program);
}

int main(int argc, char **argv)
{
    const benchmark_size *sizes = full_sizes;
    size_t size_count = sizeof(full_sizes) / sizeof(full_sizes[0]);
    int trials = DEFAULT_TRIALS;
    int show_header = 1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--quick") == 0) {
            sizes = quick_sizes;
            size_count = sizeof(quick_sizes) / sizeof(quick_sizes[0]);
        } else if (strcmp(argv[i], "--no-header") == 0) {
            show_header = 0;
        } else if (strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
            char *end = NULL;
            const long parsed = strtol(argv[++i], &end, 10);
            if (*argv[i] == '\0' || *end != '\0' || parsed < 1 || parsed > 99 ||
                (parsed % 2) == 0) {
                fprintf(stderr, "--trials must be an odd integer from 1 to 99\n");
                return EXIT_FAILURE;
            }
            trials = (int)parsed;
        } else {
            usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    const uint64_t maximum = sizes[size_count - 1].points;
    void *buffer = allocate_buffer((size_t)maximum * sizeof(double));

    fprintf(stderr,
            "# vendor=%s generator=Sobol dimension=1 trials=%d timing=generation-only\n",
            VENDOR_NAME, trials);
    if (show_header) {
        puts("vendor,precision,dimension,target_points,generated_points,median_seconds,best_seconds,gpoints_per_second,gb_per_second");
    }

    for (int precision = 32; precision <= 64; precision += 32) {
        if ((precision == 32 && !VENDOR_HAS_F32) ||
            (precision == 64 && !VENDOR_HAS_F64)) {
            continue;
        }
        for (size_t i = 0; i < size_count; ++i) {
            if (run_case(precision, sizes[i].target, sizes[i].points,
                         trials, buffer) != 0) {
                free(buffer);
                return EXIT_FAILURE;
            }
        }
    }

    free(buffer);
    return result_sink == -1.0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
