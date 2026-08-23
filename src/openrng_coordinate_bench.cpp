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
    uint32_t dimension;
    uint32_t degree;
    uint32_t coefficient;
    std::vector<uint32_t> initial;
};

struct benchmark_size {
    uint64_t target;
    uint64_t points;
};

static const benchmark_size sizes[] = {
    {UINT64_C(65536), UINT64_C(65536)},
    {UINT64_C(131072), UINT64_C(131072)},
    {UINT64_C(1000000), UINT64_C(999424)},
    {UINT64_C(10000000), UINT64_C(10002432)},
    {UINT64_C(100000000), UINT64_C(99999744)},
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

static std::vector<direction_row> read_rows(const char *path,
                                            uint32_t last_dimension)
{
    std::ifstream input(path);
    std::string header;
    std::getline(input, header);
    if (!input) {
        std::fprintf(stderr, "cannot read direction table: %s\n", path);
        std::exit(EXIT_FAILURE);
    }

    std::vector<direction_row> rows;
    while (input && (rows.empty() || rows.back().dimension < last_dimension)) {
        direction_row row{};
        input >> row.dimension >> row.degree >> row.coefficient;
        if (!input) {
            break;
        }
        row.initial.resize(row.degree);
        for (uint32_t &value : row.initial) {
            input >> value;
        }
        rows.push_back(std::move(row));
    }

    if (rows.empty() || rows.back().dimension != last_dimension) {
        std::fprintf(stderr, "dimension %u is absent from %s\n",
                     last_dimension, path);
        std::exit(EXIT_FAILURE);
    }
    return rows;
}

static uint32_t encoded_polynomial(const direction_row &row)
{
    return 1u | (row.coefficient << 1u) | (1u << row.degree);
}

static std::vector<unsigned int>
custom_one_coordinate_params(const direction_row &row)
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

static std::vector<unsigned int>
full_dimension_params(const std::vector<direction_row> &rows,
                      uint32_t dimensions)
{
    uint32_t max_degree = 0;
    for (const direction_row &row : rows) {
        max_degree = std::max(max_degree, row.degree);
    }

    std::vector<unsigned int> params(
        dimensions + 3u + (dimensions - 1u) * max_degree, 0u);
    params[0] = dimensions;
    params[1] = VSL_USER_QRNG_INITIAL_VALUES;
    params[2] = VSL_USER_INIT_DIRECTION_NUMBERS |
                VSL_USER_PRIMITIVE_POLYMS;

    for (uint32_t i = 0; i < dimensions - 1u; ++i) {
        const direction_row &row = rows[i];
        params[3u + i] = encoded_polynomial(row);
        std::copy(row.initial.begin(), row.initial.end(),
                  params.begin() + 3u + dimensions + i * max_degree);
    }
    params[2u + dimensions] = max_degree;
    return params;
}

enum class mode {
    builtin_one,
    custom_one,
    leapfrog_full,
};

static const char *mode_name(mode selected, uint32_t coordinate)
{
    static char name[80];
    switch (selected) {
    case mode::builtin_one:
        return "OpenRNG-coordinate-1-builtin1d";
    case mode::custom_one:
        std::snprintf(name, sizeof(name),
                      "OpenRNG-coordinate-%u-custom1d", coordinate);
        return name;
    case mode::leapfrog_full:
        std::snprintf(name, sizeof(name),
                      "OpenRNG-coordinate-%u-leapfrog%ud", coordinate,
                      coordinate);
        return name;
    }
    return "unknown";
}

static VSLStreamStatePtr create_stream(
    mode selected, uint32_t coordinate,
    const std::vector<unsigned int> &custom_params,
    const std::vector<unsigned int> &full_params)
{
    VSLStreamStatePtr stream = nullptr;
    int status;
    if (selected == mode::builtin_one) {
        status = vslNewStream(&stream, VSL_BRNG_SOBOL, 1);
    } else {
        const std::vector<unsigned int> &params =
            selected == mode::custom_one ? custom_params : full_params;
        status = vslNewStreamEx(&stream, VSL_BRNG_SOBOL,
                                static_cast<openrng_int_t>(params.size()),
                                params.data());
    }
    if (status == 0 && selected == mode::leapfrog_full) {
        status = vslLeapfrogStream(stream,
                                   static_cast<openrng_int_t>(coordinate - 1u),
                                   static_cast<openrng_int_t>(coordinate));
    }
    if (status != 0) {
        std::fprintf(stderr, "stream initialization failed: %d\n", status);
        std::exit(EXIT_FAILURE);
    }
    return stream;
}

template <typename Real>
static int generate(VSLStreamStatePtr stream, uint64_t count, Real *output);

template <>
int generate<float>(VSLStreamStatePtr stream, uint64_t count, float *output)
{
    return vsRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream,
                        static_cast<openrng_int_t>(count), output, 0.0f, 1.0f);
}

template <>
int generate<double>(VSLStreamStatePtr stream, uint64_t count, double *output)
{
    return vdRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream,
                        static_cast<openrng_int_t>(count), output, 0.0, 1.0);
}

template <typename Real>
static void verify_coordinate(uint32_t coordinate,
                              const std::vector<unsigned int> &custom_params,
                              const std::vector<unsigned int> &full_params)
{
    constexpr uint64_t count = 4096;
    std::vector<Real> custom(count);
    std::vector<Real> leapfrog(count);
    VSLStreamStatePtr custom_stream =
        create_stream(mode::custom_one, coordinate, custom_params, full_params);
    VSLStreamStatePtr leapfrog_stream =
        create_stream(mode::leapfrog_full, coordinate, custom_params,
                      full_params);

    const int custom_status = generate(custom_stream, count, custom.data());
    const int leapfrog_status =
        generate(leapfrog_stream, count, leapfrog.data());
    if (custom_status != 0 || leapfrog_status != 0) {
        std::fprintf(stderr, "coordinate verification generation failed\n");
        std::exit(EXIT_FAILURE);
    }
    if (std::memcmp(custom.data(), leapfrog.data(),
                    static_cast<size_t>(count) * sizeof(Real)) != 0) {
        for (uint64_t i = 0; i < count; ++i) {
            if (custom[i] != leapfrog[i]) {
                std::fprintf(stderr,
                             "coordinate verification mismatch at %llu: "
                             "custom=%.17g leapfrog=%.17g\n",
                             static_cast<unsigned long long>(i),
                             static_cast<double>(custom[i]),
                             static_cast<double>(leapfrog[i]));
                break;
            }
        }
        std::exit(EXIT_FAILURE);
    }
    if (vslDeleteStream(&custom_stream) != 0 ||
        vslDeleteStream(&leapfrog_stream) != 0) {
        std::fprintf(stderr, "coordinate verification cleanup failed\n");
        std::exit(EXIT_FAILURE);
    }
    std::fprintf(stderr,
                 "verified coordinate %u f%zu: %llu values match exactly\n",
                 coordinate, sizeof(Real) * 8u,
                 static_cast<unsigned long long>(count));
}

template <typename Real>
static void run_case(mode selected, uint32_t coordinate,
                     const std::vector<unsigned int> &custom_params,
                     const std::vector<unsigned int> &full_params,
                     uint64_t target, uint64_t count, int trials, Real *buffer)
{
    VSLStreamStatePtr stream =
        create_stream(selected, coordinate, custom_params, full_params);
    if (generate(stream, count, buffer) != 0) {
        std::fprintf(stderr, "warm-up generation failed\n");
        std::exit(EXIT_FAILURE);
    }

    std::vector<double> times(static_cast<size_t>(trials));
    for (int trial = 0; trial < trials; ++trial) {
        const double begin = now_seconds();
        const int status = generate(stream, count, buffer);
        const double end = now_seconds();
        if (status != 0) {
            std::fprintf(stderr, "generation failed: %d\n", status);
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

    if (vslDeleteStream(&stream) != 0) {
        std::fprintf(stderr, "stream deletion failed\n");
        std::exit(EXIT_FAILURE);
    }

    std::sort(times.begin(), times.end());
    const double median = times[trials / 2];
    const double best = times[0];
    const double gpoints = static_cast<double>(count) / median / 1.0e9;
    const double gbps = static_cast<double>(count) * sizeof(Real) /
                        median / 1.0e9;
    const uint32_t reported_coordinate =
        selected == mode::builtin_one ? 1u : coordinate;
    std::printf("%s,f%zu,%u,%llu,%llu,%.9f,%.9f,%.6f,%.6f\n",
                mode_name(selected, coordinate), sizeof(Real) * 8u,
                reported_coordinate, static_cast<unsigned long long>(target),
                static_cast<unsigned long long>(count), median, best,
                gpoints, gbps);
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        std::fprintf(stderr,
                     "Usage: %s DIRECTION_FILE COORDINATE ODD_TRIALS\n",
                     argv[0]);
        return EXIT_FAILURE;
    }

    const uint32_t coordinate =
        static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
    const int trials = static_cast<int>(std::strtol(argv[3], nullptr, 10));
    if (coordinate < 2 || trials < 1 || trials > 99 || (trials % 2) == 0) {
        std::fprintf(stderr, "coordinate must be >=2; trials must be odd 1..99\n");
        return EXIT_FAILURE;
    }

    const std::vector<direction_row> rows = read_rows(argv[1], coordinate);
    const direction_row &target_row = rows[coordinate - 2u];
    if (target_row.dimension != coordinate) {
        std::fprintf(stderr, "direction table is not consecutively ordered\n");
        return EXIT_FAILURE;
    }
    const std::vector<unsigned int> custom_params =
        custom_one_coordinate_params(target_row);
    const std::vector<unsigned int> full_params =
        full_dimension_params(rows, coordinate);

    verify_coordinate<float>(coordinate, custom_params, full_params);
    verify_coordinate<double>(coordinate, custom_params, full_params);

    const uint64_t maximum = sizes[sizeof(sizes) / sizeof(sizes[0]) - 1].points;
    void *memory = nullptr;
    const int alloc_status =
        posix_memalign(&memory, 64, static_cast<size_t>(maximum) * sizeof(double));
    if (alloc_status != 0) {
        errno = alloc_status;
        std::perror("posix_memalign");
        return EXIT_FAILURE;
    }
    std::memset(memory, 0, static_cast<size_t>(maximum) * sizeof(double));

    std::puts("vendor,precision,coordinate,target_points,generated_points,median_seconds,best_seconds,gpoints_per_second,gb_per_second");
    for (mode selected : {mode::builtin_one, mode::custom_one,
                          mode::leapfrog_full}) {
        for (const benchmark_size &size : sizes) {
            run_case<float>(selected, coordinate, custom_params, full_params,
                            size.target, size.points, trials,
                            static_cast<float *>(memory));
        }
        for (const benchmark_size &size : sizes) {
            run_case<double>(selected, coordinate, custom_params, full_params,
                             size.target, size.points, trials,
                             static_cast<double *>(memory));
        }
    }

    std::free(memory);
    return result_sink == -1.0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
