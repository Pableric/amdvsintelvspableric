#include "sobol_scheduled.hpp"

#include <openrng.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <time.h>
#include <vector>

struct direction_row {
    uint32_t dimension{};
    uint32_t degree{};
    uint32_t coefficient{};
    std::vector<uint32_t> initial;
};

struct benchmark_size {
    uint64_t target;
    uint64_t points;
};

static const benchmark_size full_sizes[] = {
    {UINT64_C(65536), UINT64_C(65536)},
    {UINT64_C(131072), UINT64_C(131072)},
    {UINT64_C(1000000), UINT64_C(999424)},
    {UINT64_C(10000000), UINT64_C(10002432)},
    {UINT64_C(100000000), UINT64_C(99999744)},
};

static const benchmark_size quick_sizes[] = {
    {UINT64_C(65536), UINT64_C(65536)},
    {UINT64_C(131072), UINT64_C(131072)},
    {UINT64_C(1000000), UINT64_C(999424)},
};

static volatile double result_sink;

static double now_seconds()
{
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) {
        std::perror("clock_gettime");
        std::exit(EXIT_FAILURE);
    }
    return static_cast<double>(ts.tv_sec) +
           static_cast<double>(ts.tv_nsec) * 1.0e-9;
}

static direction_row read_row(const char *path, uint32_t coordinate)
{
    std::ifstream input(path);
    std::string header;
    std::getline(input, header);
    if (!input) {
        std::fprintf(stderr, "cannot read direction table: %s\n", path);
        std::exit(EXIT_FAILURE);
    }

    while (input) {
        direction_row row;
        input >> row.dimension >> row.degree >> row.coefficient;
        if (!input)
            break;
        row.initial.resize(row.degree);
        for (uint32_t &value : row.initial)
            input >> value;
        if (row.dimension == coordinate)
            return row;
        if (row.dimension > coordinate)
            break;
    }
    std::fprintf(stderr, "coordinate %u is absent from %s\n", coordinate,
                 path);
    std::exit(EXIT_FAILURE);
}

static uint32_t encoded_polynomial(const direction_row &row)
{
    return 1u | (row.coefficient << 1u) | (1u << row.degree);
}

static std::vector<unsigned int>
openrng_custom_params(const direction_row &row)
{
    std::vector<unsigned int> params(5u + row.degree, 0u);
    params[0] = 1;
    params[1] = VSL_USER_QRNG_INITIAL_VALUES;
    params[2] = VSL_USER_INIT_DIRECTION_NUMBERS |
                VSL_USER_PRIMITIVE_POLYMS |
                VSL_QRNG_OVERRIDE_1ST_DIM_INIT;
    params[3] = encoded_polynomial(row);
    params[4] = row.degree;
    std::copy(row.initial.begin(), row.initial.end(), params.begin() + 5);
    return params;
}

static VSLStreamStatePtr
create_reference_stream(uint32_t coordinate,
                        const std::vector<unsigned int> &params)
{
    VSLStreamStatePtr stream = nullptr;
    const int status = coordinate == 1
        ? vslNewStream(&stream, VSL_BRNG_SOBOL, 1)
        : vslNewStreamEx(&stream, VSL_BRNG_SOBOL,
                         static_cast<openrng_int_t>(params.size()),
                         params.data());
    if (status != 0) {
        std::fprintf(stderr, "OpenRNG reference initialization failed: %d\n",
                     status);
        std::exit(EXIT_FAILURE);
    }
    return stream;
}

template <typename Real>
static int reference_generate(VSLStreamStatePtr stream, uint64_t count,
                              Real *output);

template <>
int reference_generate<float>(VSLStreamStatePtr stream, uint64_t count,
                              float *output)
{
    return vsRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream,
                        static_cast<openrng_int_t>(count), output, 0.0f, 1.0f);
}

template <>
int reference_generate<double>(VSLStreamStatePtr stream, uint64_t count,
                               double *output)
{
    return vdRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream,
                        static_cast<openrng_int_t>(count), output, 0.0, 1.0);
}

template <typename Real>
static void verify(uint32_t coordinate,
                   const std::array<uint32_t, 32> &directions,
                   const std::vector<unsigned int> &params, uint64_t total)
{
    constexpr uint64_t chunk_size = UINT64_C(262147);
    std::vector<Real> expected(chunk_size);
    std::vector<Real> actual(chunk_size);
    VSLStreamStatePtr reference =
        create_reference_stream(coordinate, params);
    scheduled_sobol::generator stream(directions);
    for (uint64_t processed = 0; processed < total;) {
        const uint64_t count = std::min(chunk_size, total - processed);
        if (reference_generate(reference, count, expected.data()) != 0) {
            std::fprintf(stderr, "OpenRNG verification generation failed\n");
            std::exit(EXIT_FAILURE);
        }
        if (!stream.generate(actual.data(), count)) {
            std::fprintf(stderr, "scheduled verification generation failed\n");
            std::exit(EXIT_FAILURE);
        }
        if (std::memcmp(expected.data(), actual.data(),
                        static_cast<size_t>(count) * sizeof(Real)) != 0) {
            for (uint64_t i = 0; i < count; ++i) {
                if (expected[i] != actual[i]) {
                    std::fprintf(stderr,
                                 "verification mismatch at %llu: "
                                 "expected=%.17g actual=%.17g\n",
                                 static_cast<unsigned long long>(processed + i),
                                 static_cast<double>(expected[i]),
                                 static_cast<double>(actual[i]));
                    break;
                }
            }
            std::exit(EXIT_FAILURE);
        }
        processed += count;
    }
    if (vslDeleteStream(&reference) != 0) {
        std::fprintf(stderr, "OpenRNG verification cleanup failed\n");
        std::exit(EXIT_FAILURE);
    }
    std::fprintf(stderr,
                 "verified coordinate %u f%zu: %llu ordered values match "
                 "OpenRNG exactly\n",
                 coordinate, sizeof(Real) * 8u,
                 static_cast<unsigned long long>(total));
}

template <typename Real>
static void run_case(uint32_t coordinate,
                     const std::array<uint32_t, 32> &directions,
                     uint64_t target, uint64_t count, int trials, Real *buffer)
{
    scheduled_sobol::generator stream(directions);
    if (!stream.generate(buffer, count)) {
        std::fprintf(stderr, "warm-up generation failed\n");
        std::exit(EXIT_FAILURE);
    }

    std::vector<double> times(static_cast<size_t>(trials));
    for (int trial = 0; trial < trials; ++trial) {
        if (stream.index() + count > UINT32_MAX)
            stream = scheduled_sobol::generator(directions);
        const double begin = now_seconds();
        const bool ok = stream.generate(buffer, count);
        const double end = now_seconds();
        if (!ok) {
            std::fprintf(stderr, "timed generation failed\n");
            std::exit(EXIT_FAILURE);
        }
        times[trial] = end - begin;
    }

    const Real a = buffer[0];
    const Real b = buffer[count / 2];
    const Real c = buffer[count - 1];
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
        a < 0 || a > 1 || b < 0 || b > 1 || c < 0 || c > 1) {
        std::fprintf(stderr, "invalid sampled output\n");
        std::exit(EXIT_FAILURE);
    }
    result_sink += static_cast<double>(a + b + c);

    std::sort(times.begin(), times.end());
    const double median = times[trials / 2];
    const double best = times[0];
    const double gpoints = static_cast<double>(count) / median / 1.0e9;
    const double gbps = static_cast<double>(count) * sizeof(Real) /
                        median / 1.0e9;
    std::printf("Scheduled-ordered-AVX2,f%zu,%u,%llu,%llu,%.9f,%.9f,%.6f,%.6f\n",
                sizeof(Real) * 8u, coordinate,
                static_cast<unsigned long long>(target),
                static_cast<unsigned long long>(count), median, best,
                gpoints, gbps);
}

int main(int argc, char **argv)
{
    const char *direction_path = "-";
    uint32_t coordinate = 1;
    int trials = 5;
    bool quick = false;
    bool show_header = true;

    const bool positional =
        argc == 4 && (std::strcmp(argv[1], "-") == 0 || argv[1][0] != '-');
    if (positional) {
        direction_path = argv[1];
        coordinate = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
        trials = static_cast<int>(std::strtol(argv[3], nullptr, 10));
    } else {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--quick") == 0) {
                quick = true;
            } else if (std::strcmp(argv[i], "--no-header") == 0) {
                show_header = false;
            } else if (std::strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
                trials = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
            } else if (std::strcmp(argv[i], "--coordinate") == 0 &&
                       i + 1 < argc) {
                coordinate = static_cast<uint32_t>(
                    std::strtoul(argv[++i], nullptr, 10));
            } else if (std::strcmp(argv[i], "--direction-file") == 0 &&
                       i + 1 < argc) {
                direction_path = argv[++i];
            } else {
                std::fprintf(
                    stderr,
                    "Usage: %s [--trials ODD] [--quick] [--no-header] "
                    "[--coordinate N --direction-file FILE]\n"
                    "   or: %s DIRECTION_FILE_OR_DASH COORDINATE ODD_TRIALS\n",
                    argv[0], argv[0]);
                return EXIT_FAILURE;
            }
        }
    }
    if (coordinate < 1 || trials < 1 || trials > 99 || (trials % 2) == 0) {
        std::fprintf(stderr,
                     "coordinate must be >=1; trials must be odd 1..99\n");
        return EXIT_FAILURE;
    }
    if (coordinate > 1 && std::strcmp(direction_path, "-") == 0) {
        std::fprintf(stderr,
                     "coordinates above 1 require --direction-file FILE\n");
        return EXIT_FAILURE;
    }

    direction_row row;
    std::vector<unsigned int> reference_params;
    std::array<uint32_t, 32> directions;
    if (coordinate == 1) {
        directions = scheduled_sobol::first_coordinate_directions();
    } else {
        row = read_row(direction_path, coordinate);
        directions = scheduled_sobol::make_directions(
            {row.degree, row.coefficient, row.initial});
        reference_params = openrng_custom_params(row);
    }

    const uint64_t verification_count =
        quick ? UINT64_C(262147) : UINT64_C(100000003);
    verify<float>(coordinate, directions, reference_params,
                  verification_count);
    verify<double>(coordinate, directions, reference_params,
                   verification_count);

    const benchmark_size *selected_sizes = quick ? quick_sizes : full_sizes;
    const size_t size_count = quick
        ? sizeof(quick_sizes) / sizeof(quick_sizes[0])
        : sizeof(full_sizes) / sizeof(full_sizes[0]);
    const uint64_t maximum = selected_sizes[size_count - 1].points;
    void *memory = nullptr;
    const int alloc_status =
        posix_memalign(&memory, 64,
                       static_cast<size_t>(maximum) * sizeof(double));
    if (alloc_status != 0) {
        errno = alloc_status;
        std::perror("posix_memalign");
        return EXIT_FAILURE;
    }
    std::memset(memory, 0, static_cast<size_t>(maximum) * sizeof(double));

    if (show_header)
        std::puts("vendor,precision,coordinate,target_points,generated_points,median_seconds,best_seconds,gpoints_per_second,gb_per_second");
    for (size_t i = 0; i < size_count; ++i) {
        const benchmark_size &size = selected_sizes[i];
        run_case<float>(coordinate, directions, size.target, size.points,
                        trials, static_cast<float *>(memory));
    }
    for (size_t i = 0; i < size_count; ++i) {
        const benchmark_size &size = selected_sizes[i];
        run_case<double>(coordinate, directions, size.target, size.points,
                         trials, static_cast<double *>(memory));
    }

    std::free(memory);
    return result_sink == -1.0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
