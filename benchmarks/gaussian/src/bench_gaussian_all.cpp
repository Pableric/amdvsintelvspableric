#include <dlfcn.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "clean_gaussian_avx512.hpp"
extern "C" {
#include "sobol.h"
}

#ifndef SDK_LIBRARY_PATH
#define SDK_LIBRARY_PATH "unknown"
#endif

#ifndef SDK_BUILD_ID
#define SDK_BUILD_ID "unknown"
#endif

#ifndef MKL_ROOT_PATH
#define MKL_ROOT_PATH "unknown"
#endif

#ifndef MKL_LIBRARY_PATH
#define MKL_LIBRARY_PATH "libmkl_rt.so"
#endif

#ifndef OPENRNG_ROOT_PATH
#define OPENRNG_ROOT_PATH "unknown"
#endif

#ifndef OPENRNG_LIBRARY_PATH
#define OPENRNG_LIBRARY_PATH "libopenrng.so"
#endif

#ifndef OPENRNG_BUILD_ID
#define OPENRNG_BUILD_ID "unknown"
#endif

#ifndef AOCL_LIBM_LIBRARY_PATH
#define AOCL_LIBM_LIBRARY_PATH ""
#endif

#ifndef BENCH_CXX_COMPILER
#define BENCH_CXX_COMPILER "unknown"
#endif

#ifndef BENCH_CXX_FLAGS
#define BENCH_CXX_FLAGS "unknown"
#endif

#ifndef BENCH_LINK_LIBS
#define BENCH_LINK_LIBS "unknown"
#endif

namespace {

using Clock = std::chrono::steady_clock;
using VslStream = void*;

constexpr int kVslStatusOk = 0;
constexpr int kMklBrngSobol = 6 << 20;
constexpr int kOpenRngBrngSobol = 0x1005;
constexpr int kGaussianBoxMuller2 = 1;
constexpr int kGaussianIcdf = 2;

class SharedLibrary {
public:
    SharedLibrary(const char* path, int flags) : path_(path), handle_(dlopen(path, flags)) {
        if (handle_ == nullptr) {
            throw std::runtime_error("dlopen failed for " + path_ + ": " + dlerror());
        }
    }

    ~SharedLibrary() {
        if (handle_ != nullptr) {
            dlclose(handle_);
        }
    }

    SharedLibrary(const SharedLibrary&) = delete;
    SharedLibrary& operator=(const SharedLibrary&) = delete;

    template <typename Fn>
    Fn symbol(const char* name) const {
        dlerror();
        void* address = dlsym(handle_, name);
        const char* error = dlerror();
        if (error != nullptr) {
            throw std::runtime_error("dlsym failed for " + path_ + "::" + name + ": " + error);
        }
        return reinterpret_cast<Fn>(address);
    }

private:
    std::string path_;
    void* handle_ = nullptr;
};

struct VslApi {
    using NewStreamFn = int (*)(VslStream*, int, unsigned int);
    using DeleteStreamFn = int (*)(VslStream*);
    using GaussianFn = int (*)(int, VslStream, int, float*, float, float);

    explicit VslApi(const char* library_path)
        : library(library_path, RTLD_NOW | RTLD_LOCAL
#ifdef RTLD_DEEPBIND
                                    | RTLD_DEEPBIND
#endif
          ),
          new_stream(library.symbol<NewStreamFn>("vslNewStream")),
          delete_stream(library.symbol<DeleteStreamFn>("vslDeleteStream")),
          gaussian(library.symbol<GaussianFn>("vsRngGaussian")) {}

    SharedLibrary library;
    NewStreamFn new_stream;
    DeleteStreamFn delete_stream;
    GaussianFn gaussian;
};

struct MklApi : VslApi {
    using VersionFn = void (*)(char*, int);
    using SetThreadsFn = int (*)(int);
    using GetMaxThreadsFn = int (*)();

    MklApi()
        : VslApi(MKL_LIBRARY_PATH),
          version(library.symbol<VersionFn>("MKL_Get_Version_String")),
          set_threads(library.symbol<SetThreadsFn>("MKL_Set_Num_Threads_Local")),
          get_max_threads(library.symbol<GetMaxThreadsFn>("MKL_Get_Max_Threads")) {}

    VersionFn version;
    SetThreadsFn set_threads;
    GetMaxThreadsFn get_max_threads;
};

struct OpenRngApi : VslApi {
    OpenRngApi() : VslApi(OPENRNG_LIBRARY_PATH) {}
};

struct Options {
    uint64_t blocks = 1024;
    int threads = 1;
    int iterations = 10;
    int warmup = 3;
    std::string mode = "all";
    bool ram_benchmark = true;
    bool compact = false;
    std::string csv_path;
};

struct Sample {
    double seconds = 0.0;
    double checksum = 0.0;
    uint64_t finite_count = 0;
};

struct Summary {
    std::string generator;
    double setup_seconds = 0.0;
    double cold_seconds = 0.0;
    double warm_min_seconds = 0.0;
    double warm_median_seconds = 0.0;
    double warm_mean_seconds = 0.0;
    double checksum = 0.0;
    uint64_t finite_count = 0;
};

struct Comparison {
    const Summary* sdk = nullptr;
    const Summary* clean_cached = nullptr;
    const Summary* clean_streaming = nullptr;
    const Summary* clean_streaming_interleaved = nullptr;
    const Summary* clean_streaming_interleaved16 = nullptr;
    const Summary* clean_streaming_interleaved24 = nullptr;
    const Summary* clean_quadratic_interleaved24 = nullptr;
    const Summary* mkl = nullptr;
    const Summary* openrng_icdf = nullptr;
    const Summary* openrng_boxmuller2 = nullptr;
    const Summary* ram = nullptr;
};

[[noreturn]] void usage(const char* argv0) {
    std::cerr
        << "usage: " << argv0 << " [options]\n"
        << "  --blocks N       Number of SDK blocks; values = N * 8192 (default 1024)\n"
        << "  --threads N      MKL thread count to request and report (default 1)\n"
        << "  --iterations N   Warm measured iterations (default 10)\n"
        << "  --warmup N       Untimed warmup iterations before warm timing (default 3)\n"
        << "  --mode MODE      showdown, clean, sdk, mkl, openrng, both, or all\n"
        << "  --no-ram         Skip RAM write ceiling benchmark\n"
        << "  --compact        Print only the speed table and direct comparisons\n"
        << "  --csv PATH       Also write CSV output\n"
        << "  --help           Show this help\n";
    std::exit(2);
}

uint64_t parse_u64(const char* text, const char* name) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value == 0) {
        throw std::runtime_error(std::string("invalid ") + name + ": " + text);
    }
    return static_cast<uint64_t>(value);
}

int parse_int(const char* text, const char* name) {
    const uint64_t value = parse_u64(text, name);
    if (value > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(std::string("invalid ") + name + ": too large");
    }
    return static_cast<int>(value);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--help") {
            usage(argv[0]);
        } else if (arg == "--blocks") {
            options.blocks = parse_u64(need_value("--blocks"), "--blocks");
        } else if (arg == "--threads") {
            options.threads = parse_int(need_value("--threads"), "--threads");
        } else if (arg == "--iterations") {
            options.iterations = parse_int(need_value("--iterations"), "--iterations");
        } else if (arg == "--warmup") {
            options.warmup = parse_int(need_value("--warmup"), "--warmup");
        } else if (arg == "--mode") {
            options.mode = need_value("--mode");
            if (options.mode != "showdown" && options.mode != "clean" &&
                options.mode != "sdk" && options.mode != "mkl" &&
                options.mode != "openrng" && options.mode != "both" && options.mode != "all") {
                throw std::runtime_error("invalid --mode: " + options.mode);
            }
        } else if (arg == "--no-ram") {
            options.ram_benchmark = false;
        } else if (arg == "--compact") {
            options.compact = true;
        } else if (arg == "--csv") {
            options.csv_path = need_value("--csv");
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    return options;
}

std::string shell_escape_env_value(int value) {
    return std::to_string(value);
}

void configure_threads(int threads) {
    const std::string value = shell_escape_env_value(threads);
    setenv("OMP_NUM_THREADS", value.c_str(), 1);
    setenv("MKL_NUM_THREADS", value.c_str(), 1);
}

std::string cpu_model() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        const std::string key = "model name";
        if (line.compare(0, key.size(), key) == 0) {
            const std::size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string value = line.substr(colon + 1);
                value.erase(value.begin(), std::find_if(value.begin(), value.end(), [](unsigned char c) {
                    return !std::isspace(c);
                }));
                return value;
            }
        }
    }
    return "unknown";
}

std::string mkl_version_string(const MklApi* mkl) {
    if (mkl == nullptr) {
        return "not-loaded";
    }
    char buffer[198] = {};
    mkl->version(buffer, static_cast<int>(sizeof(buffer)));
    return buffer[0] == '\0' ? "unknown" : std::string(buffer);
}

std::string compiler_version() {
    std::ostringstream out;
    out << BENCH_CXX_COMPILER;
#if defined(__VERSION__)
    out << " (" << __VERSION__ << ")";
#endif
    return out.str();
}

void* aligned_alloc_or_throw(std::size_t alignment, std::size_t bytes) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, bytes) != 0) {
        throw std::runtime_error("posix_memalign failed");
    }
    return ptr;
}

Sample consume(float* output, uint64_t count, double seconds) {
    Sample sample;
    sample.seconds = seconds;
    for (uint64_t i = 0; i < count; ++i) {
        if (std::isfinite(output[i])) {
            sample.checksum += static_cast<double>(output[i]);
            ++sample.finite_count;
        }
    }
    return sample;
}

Sample consume_ram(float* output, uint64_t count, double seconds) {
    Sample sample;
    sample.seconds = seconds;
    if (count > 0) {
        sample.checksum = static_cast<double>(output[0]) + static_cast<double>(output[count - 1]);
        sample.finite_count = count;
    }
    return sample;
}

template <typename Fn>
Sample timed_call(float* output, uint64_t count, Fn&& fn) {
    const auto start = Clock::now();
    fn();
    const auto stop = Clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    return consume(output, count, seconds);
}

template <typename Fn>
Sample timed_ram_call(float* output, uint64_t count, Fn&& fn) {
    const auto start = Clock::now();
    fn();
    const auto stop = Clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    return consume_ram(output, count, seconds);
}

Summary summarize(const std::string& name, const Sample& cold, const std::vector<Sample>& warm) {
    if (warm.empty()) {
        throw std::runtime_error("no warm samples for " + name);
    }

    std::vector<double> seconds;
    seconds.reserve(warm.size());
    for (const Sample& sample : warm) {
        seconds.push_back(sample.seconds);
    }
    std::sort(seconds.begin(), seconds.end());

    Summary summary;
    summary.generator = name;
    summary.cold_seconds = cold.seconds;
    summary.warm_min_seconds = seconds.front();
    if (seconds.size() % 2 == 0) {
        summary.warm_median_seconds = 0.5 * (seconds[seconds.size() / 2 - 1] + seconds[seconds.size() / 2]);
    } else {
        summary.warm_median_seconds = seconds[seconds.size() / 2];
    }
    summary.warm_mean_seconds =
        std::accumulate(seconds.begin(), seconds.end(), 0.0) / static_cast<double>(seconds.size());
    summary.checksum = warm.back().checksum;
    summary.finite_count = warm.back().finite_count;
    return summary;
}

Summary benchmark_sdk(float* output, uint64_t blocks, uint64_t count, int warmup, int iterations) {
    const Sample cold = timed_call(output, count, [&]() {
        const int rc = generate_sobol(output, blocks);
        if (rc != 0) {
            throw std::runtime_error("generate_sobol failed with rc=" + std::to_string(rc));
        }
        _mm_sfence();
    });

    for (int i = 0; i < warmup; ++i) {
        const int rc = generate_sobol(output, blocks);
        if (rc != 0) {
            throw std::runtime_error("generate_sobol warmup failed with rc=" + std::to_string(rc));
        }
        _mm_sfence();
    }

    std::vector<Sample> warm;
    warm.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        warm.push_back(timed_call(output, count, [&]() {
            const int rc = generate_sobol(output, blocks);
            if (rc != 0) {
                throw std::runtime_error("generate_sobol failed with rc=" + std::to_string(rc));
            }
            _mm_sfence();
        }));
    }
    return summarize("sdk_generate_sobol", cold, warm);
}

using CleanGenerateFn = int (*)(float*, std::uint64_t, clean_gaussian::StoreMode);

Summary benchmark_clean(float* output,
                        uint64_t blocks,
                        uint64_t count,
                        int warmup,
                        int iterations,
                        clean_gaussian::StoreMode store_mode,
                        const std::string& name,
                        CleanGenerateFn generator = clean_gaussian::generate) {
    // Table and exact-tail construction is setup work, not generation work.
    const auto setup_start = Clock::now();
    if (generator == clean_gaussian::generate_quadratic_interleaved24) {
        clean_gaussian::prepare_quadratic_blocks(blocks);
    } else {
        clean_gaussian::prepare_blocks(blocks);
    }
    const auto setup_end = Clock::now();
    auto generate = [&]() {
        const int rc = generator(output, blocks, store_mode);
        if (rc != 0) {
            throw std::runtime_error(name + " failed with rc=" + std::to_string(rc));
        }
    };

    const Sample cold = timed_call(output, count, generate);
    for (int i = 0; i < warmup; ++i) {
        generate();
    }

    std::vector<Sample> warm;
    warm.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        warm.push_back(timed_call(output, count, generate));
    }
    Summary summary = summarize(name, cold, warm);
    summary.setup_seconds = std::chrono::duration<double>(setup_end - setup_start).count();
    return summary;
}

Summary benchmark_vsl(const VslApi& api,
                      const std::string& name,
                      int sobol_brng,
                      int method,
                      unsigned int sobol_dimensions,
                      float* output,
                      uint64_t count,
                      int warmup,
                      int iterations) {
    VslStream stream = nullptr;
    int status = api.new_stream(&stream, sobol_brng, sobol_dimensions);
    if (status != kVslStatusOk) {
        throw std::runtime_error(name + ": vslNewStream failed with status=" + std::to_string(status));
    }

    auto generate = [&]() {
        if (count > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(name + ": value count exceeds VSL 32-bit integer range");
        }
        const int rc = api.gaussian(
            method,
            stream,
            static_cast<int>(count),
            output,
            0.0f,
            1.0f);
        if (rc != kVslStatusOk) {
            throw std::runtime_error(name + ": vsRngGaussian failed with status=" + std::to_string(rc));
        }
    };

    const Sample cold = timed_call(output, count, generate);

    for (int i = 0; i < warmup; ++i) {
        generate();
    }

    std::vector<Sample> warm;
    warm.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        warm.push_back(timed_call(output, count, generate));
    }

    status = api.delete_stream(&stream);
    if (status != kVslStatusOk) {
        throw std::runtime_error(name + ": vslDeleteStream failed with status=" + std::to_string(status));
    }

    return summarize(name, cold, warm);
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
void nt_write_kernel_avx2(float* output, uint64_t count) {
    __m256 v0 = _mm256_set1_ps(0.1f);
    __m256 v1 = _mm256_set1_ps(0.2f);
    __m256 v2 = _mm256_set1_ps(0.3f);
    __m256 v3 = _mm256_set1_ps(0.4f);
    const __m256 step = _mm256_set1_ps(0.000001f);

    uint64_t i = 0;
    for (; i + 32 <= count; i += 32) {
        v0 = _mm256_add_ps(v0, step);
        v1 = _mm256_add_ps(v1, step);
        v2 = _mm256_add_ps(v2, step);
        v3 = _mm256_add_ps(v3, step);

        _mm256_stream_ps(output + i + 0, v0);
        _mm256_stream_ps(output + i + 8, v1);
        _mm256_stream_ps(output + i + 16, v2);
        _mm256_stream_ps(output + i + 24, v3);
    }
    for (; i < count; ++i) {
        output[i] = 0.0f;
    }
    _mm_sfence();
}
#endif

void ram_write_kernel(float* output, uint64_t count) {
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_cpu_supports("avx2")) {
        nt_write_kernel_avx2(output, count);
        return;
    }
#endif
#endif
    float v = 0.1f;
    for (uint64_t i = 0; i < count; ++i) {
        v += 0.000001f;
        output[i] = v;
    }
}

Summary benchmark_ram_write(float* output, uint64_t blocks, uint64_t count, int warmup, int iterations) {
    const Sample cold = timed_ram_call(output, count, [&]() {
        ram_write_kernel(output, count);
    });

    for (int i = 0; i < warmup; ++i) {
        ram_write_kernel(output, count);
    }

    std::vector<Sample> warm;
    warm.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        warm.push_back(timed_ram_call(output, count, [&]() {
            ram_write_kernel(output, count);
        }));
    }

    Summary summary = summarize("ram_nt_store_ceiling", cold, warm);
    summary.finite_count = count;
    (void)blocks;
    return summary;
}

double values_per_second(uint64_t count, double seconds) {
    return static_cast<double>(count) / seconds;
}

double ns_per_value(uint64_t count, double seconds) {
    return seconds * 1.0e9 / static_cast<double>(count);
}

double gib_per_second(uint64_t bytes, double seconds) {
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    return static_cast<double>(bytes) / gib / seconds;
}

double warm_median_gib_per_second(const Summary& summary, uint64_t bytes) {
    return gib_per_second(bytes, summary.warm_median_seconds);
}

double warm_median_values_per_second(const Summary& summary, uint64_t count) {
    return values_per_second(count, summary.warm_median_seconds);
}

const Summary* find_summary(const std::vector<Summary>& summaries, const std::string& name) {
    for (const Summary& summary : summaries) {
        if (summary.generator == name) {
            return &summary;
        }
    }
    return nullptr;
}

Comparison compare_summaries(const std::vector<Summary>& summaries) {
    Comparison comparison;
    comparison.sdk = find_summary(summaries, "sdk_generate_sobol");
    comparison.clean_cached = find_summary(summaries, "clean_avx512_cached");
    comparison.clean_streaming = find_summary(summaries, "clean_avx512_streaming");
    comparison.clean_streaming_interleaved =
        find_summary(summaries, "clean_avx512_streaming_interleaved");
    comparison.clean_streaming_interleaved16 =
        find_summary(summaries, "clean_avx512_streaming_interleaved16");
    comparison.clean_streaming_interleaved24 =
        find_summary(summaries, "clean_avx512_streaming_interleaved24");
    comparison.clean_quadratic_interleaved24 =
        find_summary(summaries, "clean_avx512_quadratic_interleaved24");
    comparison.mkl = find_summary(summaries, "mkl_vsl_sobol_gaussian_icdf");
    comparison.openrng_icdf = find_summary(summaries, "openrng_sobol_gaussian_icdf");
    comparison.openrng_boxmuller2 = find_summary(summaries, "openrng_sobol_gaussian_boxmuller2");
    comparison.ram = find_summary(summaries, "ram_nt_store_ceiling");
    return comparison;
}

std::string fmt_or_na(double value, int precision = 3) {
    if (!std::isfinite(value)) {
        return "N/A";
    }
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

void print_comparison_table(const std::vector<Summary>& summaries,
                            uint64_t count,
                            uint64_t bytes,
                            bool compact) {
    const Comparison comparison = compare_summaries(summaries);
    std::cout << "=== Speed comparison (warm median, stores included) ===\n";
    std::cout << std::left << std::setw(42) << "name"
              << std::right << std::setw(14) << "GiB/s"
              << std::setw(18) << "values/s"
              << std::setw(16) << "ns/value" << "\n";
    std::cout << std::string(90, '-') << "\n";
    for (const Summary& summary : summaries) {
        std::cout << std::left << std::setw(42) << summary.generator
                  << std::right << std::setw(14) << fmt_or_na(warm_median_gib_per_second(summary, bytes))
                  << std::setw(18) << fmt_or_na(warm_median_values_per_second(summary, count), 0)
                  << std::setw(16) << fmt_or_na(ns_per_value(count, summary.warm_median_seconds)) << "\n";
    }

    std::cout << "\n";
    auto print_clean_comparison = [&](const Summary* clean, const char* label) {
        if (clean && comparison.sdk && clean->warm_median_seconds > 0.0) {
            const double speedup = comparison.sdk->warm_median_seconds /
                                   clean->warm_median_seconds;
            std::cout << label << "_vs_SDK_speedup=" << fmt_or_na(speedup, 3) << "x"
                      << "  based_on=warm_median_time"
                      << "  clean_gibps="
                      << fmt_or_na(warm_median_gib_per_second(*clean, bytes))
                      << "  sdk_gibps="
                      << fmt_or_na(warm_median_gib_per_second(*comparison.sdk, bytes))
                      << "\n";
        }
        if (clean && comparison.ram && comparison.ram->warm_median_seconds > 0.0) {
            const double pct = 100.0 * warm_median_gib_per_second(*clean, bytes) /
                               warm_median_gib_per_second(*comparison.ram, bytes);
            std::cout << label << "_vs_RAM_write_ceiling=" << fmt_or_na(pct, 1) << "%"
                      << "  ram_benchmark=AVX2_non_temporal_store_when_available"
                      << "  ram_gibps="
                      << fmt_or_na(warm_median_gib_per_second(*comparison.ram, bytes))
                      << "\n";
        }
    };
    print_clean_comparison(comparison.clean_cached, "CleanCached");
    print_clean_comparison(comparison.clean_streaming, "CleanStreaming");
    print_clean_comparison(comparison.clean_streaming_interleaved,
                           "CleanStreamingInterleaved");
    print_clean_comparison(comparison.clean_streaming_interleaved16,
                           "CleanStreamingInterleaved16");
    print_clean_comparison(comparison.clean_streaming_interleaved24,
                           "CleanStreamingInterleaved24");
    print_clean_comparison(comparison.clean_quadratic_interleaved24,
                           "CleanQuadraticInterleaved24");
    if (comparison.sdk && comparison.mkl && comparison.mkl->warm_median_seconds > 0.0) {
        const double speedup = comparison.mkl->warm_median_seconds / comparison.sdk->warm_median_seconds;
        std::cout << "SDK_vs_MKL_speedup=" << fmt_or_na(speedup, 3) << "x"
                  << "  based_on=warm_median_time"
                  << "  sdk_gibps=" << fmt_or_na(warm_median_gib_per_second(*comparison.sdk, bytes))
                  << "  mkl_gibps=" << fmt_or_na(warm_median_gib_per_second(*comparison.mkl, bytes))
                  << "\n";
    }
    if (comparison.sdk && comparison.openrng_icdf && comparison.openrng_icdf->warm_median_seconds > 0.0) {
        const double speedup = comparison.openrng_icdf->warm_median_seconds /
                               comparison.sdk->warm_median_seconds;
        std::cout << "SDK_vs_OpenRNG_ICDF_speedup=" << fmt_or_na(speedup, 3) << "x"
                  << "  based_on=warm_median_time"
                  << "  sdk_gibps=" << fmt_or_na(warm_median_gib_per_second(*comparison.sdk, bytes))
                  << "  openrng_icdf_gibps="
                  << fmt_or_na(warm_median_gib_per_second(*comparison.openrng_icdf, bytes))
                  << "\n";
    }
    if (comparison.sdk && comparison.openrng_boxmuller2 &&
        comparison.openrng_boxmuller2->warm_median_seconds > 0.0) {
        const double speedup = comparison.openrng_boxmuller2->warm_median_seconds /
                               comparison.sdk->warm_median_seconds;
        std::cout << "SDK_vs_OpenRNG_BoxMuller2_speedup=" << fmt_or_na(speedup, 3) << "x"
                  << "  comparison_note=BoxMuller2_is_not_coordinatewise_ICDF"
                  << "\n";
    }
    if (comparison.sdk && comparison.ram && comparison.ram->warm_median_seconds > 0.0) {
        const double pct = 100.0 * warm_median_gib_per_second(*comparison.sdk, bytes) /
                           warm_median_gib_per_second(*comparison.ram, bytes);
        std::cout << "SDK_vs_RAM_write_ceiling=" << fmt_or_na(pct, 1) << "%"
                  << "  ram_benchmark=AVX2_non_temporal_store_when_available"
                  << "  ram_gibps=" << fmt_or_na(warm_median_gib_per_second(*comparison.ram, bytes))
                  << "\n";
    }
    if (comparison.sdk && !compact) {
        const double sdk_gibps = warm_median_gib_per_second(*comparison.sdk, bytes);
        const double clean_cached_gibps = comparison.clean_cached
                                              ? warm_median_gib_per_second(*comparison.clean_cached, bytes)
                                              : std::numeric_limits<double>::quiet_NaN();
        const double clean_streaming_gibps = comparison.clean_streaming
                                                 ? warm_median_gib_per_second(*comparison.clean_streaming, bytes)
                                                 : std::numeric_limits<double>::quiet_NaN();
        const double clean_streaming_interleaved_gibps =
            comparison.clean_streaming_interleaved
                ? warm_median_gib_per_second(*comparison.clean_streaming_interleaved, bytes)
                : std::numeric_limits<double>::quiet_NaN();
        const double clean_streaming_interleaved16_gibps =
            comparison.clean_streaming_interleaved16
                ? warm_median_gib_per_second(*comparison.clean_streaming_interleaved16, bytes)
                : std::numeric_limits<double>::quiet_NaN();
        const double clean_streaming_interleaved24_gibps =
            comparison.clean_streaming_interleaved24
                ? warm_median_gib_per_second(*comparison.clean_streaming_interleaved24, bytes)
                : std::numeric_limits<double>::quiet_NaN();
        const double clean_quadratic_interleaved24_gibps =
            comparison.clean_quadratic_interleaved24
                ? warm_median_gib_per_second(*comparison.clean_quadratic_interleaved24,
                                             bytes)
                : std::numeric_limits<double>::quiet_NaN();
        const double mkl_gibps = comparison.mkl ? warm_median_gib_per_second(*comparison.mkl, bytes)
                                                : std::numeric_limits<double>::quiet_NaN();
        const double openrng_icdf_gibps = comparison.openrng_icdf
                                              ? warm_median_gib_per_second(*comparison.openrng_icdf, bytes)
                                              : std::numeric_limits<double>::quiet_NaN();
        const double openrng_boxmuller2_gibps = comparison.openrng_boxmuller2
                                                    ? warm_median_gib_per_second(*comparison.openrng_boxmuller2, bytes)
                                                    : std::numeric_limits<double>::quiet_NaN();
        const double ram_gibps = comparison.ram ? warm_median_gib_per_second(*comparison.ram, bytes)
                                                : std::numeric_limits<double>::quiet_NaN();
        const double sdk_vs_mkl = comparison.mkl ? comparison.mkl->warm_median_seconds / comparison.sdk->warm_median_seconds
                                                 : std::numeric_limits<double>::quiet_NaN();
        const double sdk_vs_openrng_icdf = comparison.openrng_icdf
                                               ? comparison.openrng_icdf->warm_median_seconds /
                                                     comparison.sdk->warm_median_seconds
                                               : std::numeric_limits<double>::quiet_NaN();
        const double sdk_vs_ram = comparison.ram ? 100.0 * sdk_gibps / ram_gibps
                                                 : std::numeric_limits<double>::quiet_NaN();
        const double clean_cached_vs_sdk = comparison.clean_cached
                                               ? comparison.sdk->warm_median_seconds /
                                                     comparison.clean_cached->warm_median_seconds
                                               : std::numeric_limits<double>::quiet_NaN();
        const double clean_streaming_vs_sdk = comparison.clean_streaming
                                                  ? comparison.sdk->warm_median_seconds /
                                                        comparison.clean_streaming->warm_median_seconds
                                                  : std::numeric_limits<double>::quiet_NaN();
        const double clean_streaming_interleaved_vs_sdk =
            comparison.clean_streaming_interleaved
                ? comparison.sdk->warm_median_seconds /
                      comparison.clean_streaming_interleaved->warm_median_seconds
                : std::numeric_limits<double>::quiet_NaN();
        const double clean_streaming_interleaved16_vs_sdk =
            comparison.clean_streaming_interleaved16
                ? comparison.sdk->warm_median_seconds /
                      comparison.clean_streaming_interleaved16->warm_median_seconds
                : std::numeric_limits<double>::quiet_NaN();
        const double clean_streaming_interleaved24_vs_sdk =
            comparison.clean_streaming_interleaved24
                ? comparison.sdk->warm_median_seconds /
                      comparison.clean_streaming_interleaved24->warm_median_seconds
                : std::numeric_limits<double>::quiet_NaN();
        const double clean_quadratic_interleaved24_vs_sdk =
            comparison.clean_quadratic_interleaved24
                ? comparison.sdk->warm_median_seconds /
                      comparison.clean_quadratic_interleaved24->warm_median_seconds
                : std::numeric_limits<double>::quiet_NaN();
        std::cout << "COMPARE sdk_gibps=" << fmt_or_na(sdk_gibps)
                  << " clean_cached_gibps=" << fmt_or_na(clean_cached_gibps)
                  << " clean_streaming_gibps=" << fmt_or_na(clean_streaming_gibps)
                  << " clean_streaming_interleaved_gibps="
                  << fmt_or_na(clean_streaming_interleaved_gibps)
                  << " clean_streaming_interleaved16_gibps="
                  << fmt_or_na(clean_streaming_interleaved16_gibps)
                  << " clean_streaming_interleaved24_gibps="
                  << fmt_or_na(clean_streaming_interleaved24_gibps)
                  << " clean_quadratic_interleaved24_gibps="
                  << fmt_or_na(clean_quadratic_interleaved24_gibps)
                  << " mkl_gibps=" << fmt_or_na(mkl_gibps)
                  << " openrng_icdf_gibps=" << fmt_or_na(openrng_icdf_gibps)
                  << " openrng_boxmuller2_gibps=" << fmt_or_na(openrng_boxmuller2_gibps)
                  << " ram_write_gibps=" << fmt_or_na(ram_gibps)
                  << " sdk_vs_mkl_speedup=" << fmt_or_na(sdk_vs_mkl, 3)
                  << " sdk_vs_openrng_icdf_speedup=" << fmt_or_na(sdk_vs_openrng_icdf, 3)
                  << " sdk_vs_ram_write_ceiling_pct=" << fmt_or_na(sdk_vs_ram, 1)
                  << " clean_cached_vs_sdk_speedup=" << fmt_or_na(clean_cached_vs_sdk, 3)
                  << " clean_streaming_vs_sdk_speedup=" << fmt_or_na(clean_streaming_vs_sdk, 3)
                  << " clean_streaming_interleaved_vs_sdk_speedup="
                  << fmt_or_na(clean_streaming_interleaved_vs_sdk, 3)
                  << " clean_streaming_interleaved16_vs_sdk_speedup="
                  << fmt_or_na(clean_streaming_interleaved16_vs_sdk, 3)
                  << " clean_streaming_interleaved24_vs_sdk_speedup="
                  << fmt_or_na(clean_streaming_interleaved24_vs_sdk, 3)
                  << " clean_quadratic_interleaved24_vs_sdk_speedup="
                  << fmt_or_na(clean_quadratic_interleaved24_vs_sdk, 3)
                  << "\n";
    }
    std::cout << "\n";
}

void print_summary(const Summary& summary,
                   uint64_t blocks,
                   uint64_t count,
                   uint64_t bytes,
                   const Options& options,
                   int mkl_max_threads) {
    std::cout << "generator=" << summary.generator << "\n";
    std::cout << "blocks=" << blocks << " values=" << count << " bytes_written=" << bytes << "\n";
    std::cout << "stores_included=true checksum_outside_timing=true"
              << " setup_seconds=" << summary.setup_seconds << "\n";
    std::cout << "threads_requested=" << options.threads
              << " mkl_max_threads_after_set=" << mkl_max_threads
              << " sdk_thread_api=none caller_threads=1\n";
    std::cout << std::setprecision(9) << std::fixed;
    std::cout << "cold_seconds=" << summary.cold_seconds
              << " cold_values_per_s=" << values_per_second(count, summary.cold_seconds)
              << " cold_ns_per_value=" << ns_per_value(count, summary.cold_seconds)
              << " cold_gib_per_s=" << gib_per_second(bytes, summary.cold_seconds) << "\n";
    std::cout << "warm_min_seconds=" << summary.warm_min_seconds
              << " warm_min_values_per_s=" << values_per_second(count, summary.warm_min_seconds)
              << " warm_min_ns_per_value=" << ns_per_value(count, summary.warm_min_seconds)
              << " warm_min_gib_per_s=" << gib_per_second(bytes, summary.warm_min_seconds) << "\n";
    std::cout << "warm_median_seconds=" << summary.warm_median_seconds
              << " warm_median_values_per_s=" << values_per_second(count, summary.warm_median_seconds)
              << " warm_median_ns_per_value=" << ns_per_value(count, summary.warm_median_seconds)
              << " warm_median_gib_per_s=" << gib_per_second(bytes, summary.warm_median_seconds) << "\n";
    std::cout << "warm_mean_seconds=" << summary.warm_mean_seconds
              << " warm_mean_values_per_s=" << values_per_second(count, summary.warm_mean_seconds)
              << " warm_mean_ns_per_value=" << ns_per_value(count, summary.warm_mean_seconds)
              << " warm_mean_gib_per_s=" << gib_per_second(bytes, summary.warm_mean_seconds) << "\n";
    std::cout << "finite_count=" << summary.finite_count << " checksum=" << summary.checksum << "\n";
    std::cout << "RESULT name=" << summary.generator
              << " mode=warm"
              << " blocks=" << blocks
              << " values=" << count
              << " bytes=" << bytes
              << " median_seconds=" << summary.warm_median_seconds
              << " median_gibps=" << warm_median_gib_per_second(summary, bytes)
              << " median_values_per_s=" << warm_median_values_per_second(summary, count)
              << " median_ns_per_value=" << ns_per_value(count, summary.warm_median_seconds)
              << "\n";
    std::cout << "\n";
}

void write_csv(const std::string& path,
               const std::vector<Summary>& summaries,
               uint64_t blocks,
               uint64_t count,
               uint64_t bytes,
               const Options& options) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to open CSV path: " + path);
    }
    out << "generator,blocks,values,bytes_written,stores_included,threads_requested,"
        << "setup_seconds,cold_seconds,warm_min_seconds,warm_median_seconds,warm_mean_seconds,"
        << "warm_median_values_per_s,warm_median_ns_per_value,warm_median_gib_per_s,"
        << "sdk_vs_mkl_speedup,sdk_vs_openrng_icdf_speedup,"
        << "sdk_vs_openrng_boxmuller2_speedup,sdk_vs_ram_write_ceiling_pct,"
        << "finite_count,checksum\n";
    out << std::setprecision(17);
    const Comparison comparison = compare_summaries(summaries);
    for (const Summary& summary : summaries) {
        double sdk_vs_mkl = std::numeric_limits<double>::quiet_NaN();
        double sdk_vs_openrng_icdf = std::numeric_limits<double>::quiet_NaN();
        double sdk_vs_openrng_boxmuller2 = std::numeric_limits<double>::quiet_NaN();
        double sdk_vs_ram = std::numeric_limits<double>::quiet_NaN();
        if (comparison.sdk && comparison.mkl && summary.generator == comparison.sdk->generator) {
            sdk_vs_mkl = comparison.mkl->warm_median_seconds / comparison.sdk->warm_median_seconds;
        }
        if (comparison.sdk && comparison.openrng_icdf &&
            summary.generator == comparison.sdk->generator) {
            sdk_vs_openrng_icdf = comparison.openrng_icdf->warm_median_seconds /
                                      comparison.sdk->warm_median_seconds;
        }
        if (comparison.sdk && comparison.openrng_boxmuller2 &&
            summary.generator == comparison.sdk->generator) {
            sdk_vs_openrng_boxmuller2 = comparison.openrng_boxmuller2->warm_median_seconds /
                                            comparison.sdk->warm_median_seconds;
        }
        if (comparison.sdk && comparison.ram && summary.generator == comparison.sdk->generator) {
            sdk_vs_ram = 100.0 * warm_median_gib_per_second(*comparison.sdk, bytes) /
                         warm_median_gib_per_second(*comparison.ram, bytes);
        }
        out << summary.generator << ','
            << blocks << ','
            << count << ','
            << bytes << ','
            << "true" << ','
            << options.threads << ','
            << summary.setup_seconds << ','
            << summary.cold_seconds << ','
            << summary.warm_min_seconds << ','
            << summary.warm_median_seconds << ','
            << summary.warm_mean_seconds << ','
            << values_per_second(count, summary.warm_median_seconds) << ','
            << ns_per_value(count, summary.warm_median_seconds) << ','
            << gib_per_second(bytes, summary.warm_median_seconds) << ','
            << sdk_vs_mkl << ','
            << sdk_vs_openrng_icdf << ','
            << sdk_vs_openrng_boxmuller2 << ','
            << sdk_vs_ram << ','
            << summary.finite_count << ','
            << summary.checksum << '\n';
    }
}

void print_environment(const Options& options, const MklApi* mkl) {
    std::cout << "benchmark=clean-vs-sdk-vs-intel-oneMKL-vs-amd-openrng\n";
    std::cout << "cpu_model=" << cpu_model() << "\n";
    std::cout << "compiler=" << compiler_version() << "\n";
    std::cout << "compile_flags=" << BENCH_CXX_FLAGS << "\n";
    std::cout << "link_libraries=" << BENCH_LINK_LIBS << "\n";
    std::cout << "sdk_library=" << SDK_LIBRARY_PATH << "\n";
    std::cout << "sdk_build_id=" << SDK_BUILD_ID << "\n";
    std::cout << "mkl_root=" << MKL_ROOT_PATH << "\n";
    std::cout << "mkl_library=" << MKL_LIBRARY_PATH << "\n";
    std::cout << "mkl_version=" << mkl_version_string(mkl) << "\n";
    std::cout << "openrng_root=" << OPENRNG_ROOT_PATH << "\n";
    std::cout << "openrng_library=" << OPENRNG_LIBRARY_PATH << "\n";
    std::cout << "openrng_build_id=" << OPENRNG_BUILD_ID << "\n";
    std::cout << "aocl_libm_library=" << AOCL_LIBM_LIBRARY_PATH << "\n";
    std::cout << "requested_mode=" << options.mode
              << " iterations=" << options.iterations
              << " warmup=" << options.warmup
              << " ram_benchmark=" << (options.ram_benchmark ? "enabled" : "disabled") << "\n";
    std::cout << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        configure_threads(options.threads);

        const bool run_mkl = options.mode == "mkl" || options.mode == "both" ||
                             options.mode == "all";
        const bool run_openrng = options.mode == "openrng" || options.mode == "all";
        const bool showdown = options.mode == "showdown";
        const bool run_sdk = options.mode == "sdk" || options.mode == "both" ||
                             options.mode == "all" || showdown;
        const bool run_clean = options.mode == "clean" || options.mode == "all" ||
                               showdown;

        std::unique_ptr<MklApi> mkl;
        if (run_mkl) {
            mkl = std::make_unique<MklApi>();
            mkl->set_threads(options.threads);
        }

        std::unique_ptr<SharedLibrary> aocl_libm;
        std::unique_ptr<OpenRngApi> openrng;
        if (run_openrng) {
            if (std::strlen(AOCL_LIBM_LIBRARY_PATH) != 0) {
                aocl_libm = std::make_unique<SharedLibrary>(AOCL_LIBM_LIBRARY_PATH,
                                                            RTLD_NOW | RTLD_GLOBAL);
            }
            openrng = std::make_unique<OpenRngApi>();
        }

        if (options.blocks > std::numeric_limits<uint64_t>::max() / SOBOL_BLOCK_SIZE) {
            throw std::runtime_error("--blocks is too large");
        }
        if ((run_clean || run_sdk) && options.blocks > clean_gaussian::kMaxBlocks) {
            throw std::runtime_error("--blocks exceeds the dimension-1 Sobol period");
        }
        const uint64_t count = options.blocks * SOBOL_BLOCK_SIZE;
        if (count > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
            throw std::runtime_error("value count is too large");
        }
        const uint64_t bytes = count * sizeof(float);
        float* output = static_cast<float*>(aligned_alloc_or_throw(64, static_cast<std::size_t>(bytes)));

        if (!options.compact) {
            print_environment(options, mkl.get());
        }

        std::vector<Summary> summaries;
        if (run_sdk) {
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_sdk(output, options.blocks, count, options.warmup, options.iterations));
        }
        if (run_clean) {
            if (!showdown) {
                std::fill(output, output + count, 0.0f);
                summaries.push_back(benchmark_clean(output,
                                                    options.blocks,
                                                    count,
                                                    options.warmup,
                                                    options.iterations,
                                                    clean_gaussian::StoreMode::cached,
                                                    "clean_avx512_cached"));
                std::fill(output, output + count, 0.0f);
                summaries.push_back(benchmark_clean(output,
                                                    options.blocks,
                                                    count,
                                                    options.warmup,
                                                    options.iterations,
                                                    clean_gaussian::StoreMode::streaming,
                                                    "clean_avx512_streaming"));
            }
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_clean(
                output,
                options.blocks,
                count,
                options.warmup,
                options.iterations,
                clean_gaussian::StoreMode::streaming,
                "clean_avx512_streaming_interleaved",
                clean_gaussian::generate_interleaved));
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_clean(
                output,
                options.blocks,
                count,
                options.warmup,
                options.iterations,
                clean_gaussian::StoreMode::streaming,
                "clean_avx512_streaming_interleaved16",
                clean_gaussian::generate_interleaved16));
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_clean(
                output,
                options.blocks,
                count,
                options.warmup,
                options.iterations,
                clean_gaussian::StoreMode::streaming,
                "clean_avx512_streaming_interleaved24",
                clean_gaussian::generate_interleaved24));
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_clean(
                output,
                options.blocks,
                count,
                options.warmup,
                options.iterations,
                clean_gaussian::StoreMode::streaming,
                "clean_avx512_quadratic_interleaved24",
                clean_gaussian::generate_quadratic_interleaved24));
        }
        if (run_mkl) {
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_vsl(*mkl,
                                              "mkl_vsl_sobol_gaussian_icdf",
                                              kMklBrngSobol,
                                              kGaussianIcdf,
                                              1,
                                              output,
                                              count,
                                              options.warmup,
                                              options.iterations));
        }
        if (run_openrng) {
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_vsl(*openrng,
                                              "openrng_sobol_gaussian_icdf",
                                              kOpenRngBrngSobol,
                                              kGaussianIcdf,
                                              1,
                                              output,
                                              count,
                                              options.warmup,
                                              options.iterations));
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_vsl(*openrng,
                                              "openrng_sobol_gaussian_boxmuller2",
                                              kOpenRngBrngSobol,
                                              kGaussianBoxMuller2,
                                              2,
                                              output,
                                              count,
                                              options.warmup,
                                              options.iterations));
        }
        if (options.ram_benchmark) {
            std::fill(output, output + count, 0.0f);
            summaries.push_back(benchmark_ram_write(output, options.blocks, count, options.warmup, options.iterations));
        }

        print_comparison_table(summaries, count, bytes, options.compact);
        if (!options.compact) {
            for (const Summary& summary : summaries) {
                const int mkl_max_threads = mkl ? mkl->get_max_threads() : 0;
                print_summary(summary, options.blocks, count, bytes, options, mkl_max_threads);
            }
        }

        if (!options.csv_path.empty()) {
            write_csv(options.csv_path, summaries, options.blocks, count, bytes, options);
        }

        std::free(output);
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
