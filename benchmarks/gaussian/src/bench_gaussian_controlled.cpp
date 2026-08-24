#include "clean_gaussian_avx512.hpp"

extern "C" {
#include "sobol.h"
}

#include <immintrin.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kMaxBlocks = 1U << 19;
constexpr const char* kHeaderSha256 =
    "cb64dbc837a76051fb680635534b256b941b9cc3eb8d1a38137ccb89c4374fb5";
constexpr const char* kLibrarySha256 =
    "c2167b7d2dbacf92145e4c50822726c2d50bf3529364595b2370b29e567db393";

enum class Variant {
    clean_interleaved24,
    clean_block_streaming,
    sdk_baseline,
    sdk_dynamic,
    sdk_steady_baseline,
    sdk_steady_dynamic,
};

struct Options {
    std::uint64_t blocks = 12207;
    int warmup = 2;
    int quartets = 15;
    std::string a;
    std::string b;
    std::string single;
};

struct Counters {
    long long cycles = -1;
    long long instructions = -1;
    long long cache_misses = -1;
    long long branches = -1;
    long long branch_misses = -1;
};

struct Sample {
    double seconds = 0.0;
    Counters counters;
};

[[noreturn]] void usage(const char* argv0) {
    std::cerr
        << "usage:\n"
        << "  " << argv0
        << " --a VARIANT --b VARIANT [--blocks N] [--warmup N] [--quartets N]\n"
        << "  " << argv0 << " --single VARIANT [--blocks N]\n"
        << "variants: clean_interleaved24, clean_block_streaming, sdk_baseline,\n"
        << "          sdk_dynamic, sdk_steady_baseline, sdk_steady_dynamic\n";
    std::exit(2);
}

std::uint64_t parse_u64(const char* text, const char* option) {
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (text[0] == '\0' || end == nullptr || *end != '\0') {
        throw std::runtime_error(std::string("invalid value for ") + option);
    }
    return static_cast<std::uint64_t>(value);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto require_value = [&]() -> const char* {
            if (++i >= argc) {
                usage(argv[0]);
            }
            return argv[i];
        };
        if (argument == "--blocks") {
            options.blocks = parse_u64(require_value(), "--blocks");
        } else if (argument == "--warmup") {
            options.warmup = static_cast<int>(parse_u64(require_value(), "--warmup"));
        } else if (argument == "--quartets") {
            options.quartets = static_cast<int>(parse_u64(require_value(), "--quartets"));
        } else if (argument == "--a") {
            options.a = require_value();
        } else if (argument == "--b") {
            options.b = require_value();
        } else if (argument == "--single") {
            options.single = require_value();
        } else if (argument == "--help") {
            usage(argv[0]);
        } else {
            usage(argv[0]);
        }
    }
    if (options.blocks == 0U || options.blocks > kMaxBlocks || options.warmup < 0 ||
        options.quartets <= 0) {
        throw std::runtime_error("invalid block, warmup, or quartet count");
    }
    const bool pair = !options.a.empty() || !options.b.empty();
    if ((!options.single.empty() && pair) ||
        (options.single.empty() && (options.a.empty() || options.b.empty()))) {
        usage(argv[0]);
    }
    return options;
}

Variant parse_variant(const std::string& name) {
    if (name == "clean_interleaved24") return Variant::clean_interleaved24;
    if (name == "clean_block_streaming") return Variant::clean_block_streaming;
    if (name == "sdk_baseline") return Variant::sdk_baseline;
    if (name == "sdk_dynamic") return Variant::sdk_dynamic;
    if (name == "sdk_steady_baseline") return Variant::sdk_steady_baseline;
    if (name == "sdk_steady_dynamic") return Variant::sdk_steady_dynamic;
    throw std::runtime_error("unknown variant: " + name);
}

const char* variant_name(Variant variant) {
    switch (variant) {
        case Variant::clean_interleaved24: return "clean_interleaved24";
        case Variant::clean_block_streaming: return "clean_block_streaming";
        case Variant::sdk_baseline: return "sdk_baseline";
        case Variant::sdk_dynamic: return "sdk_dynamic";
        case Variant::sdk_steady_baseline: return "sdk_steady_baseline";
        case Variant::sdk_steady_dynamic: return "sdk_steady_dynamic";
    }
    return "unknown";
}

bool is_clean(Variant variant) {
    return variant == Variant::clean_interleaved24 ||
           variant == Variant::clean_block_streaming;
}

int invoke(Variant variant, float* output, std::uint64_t blocks) {
    switch (variant) {
        case Variant::clean_interleaved24:
            return clean_gaussian::generate_interleaved24(
                output, blocks, clean_gaussian::StoreMode::streaming);
        case Variant::clean_block_streaming:
            return clean_gaussian::generate(
                output, blocks, clean_gaussian::StoreMode::streaming);
        case Variant::sdk_baseline:
            return generate_sobol(output, blocks);
        case Variant::sdk_dynamic:
            return generate_sobol_dynamic(output, blocks);
        case Variant::sdk_steady_baseline:
            return generate_sobol_steady_baseline(output, blocks);
        case Variant::sdk_steady_dynamic:
            return generate_sobol_steady_dynamic(output, blocks);
    }
    return -1;
}

int open_counter(std::uint64_t config, int group_fd) {
    perf_event_attr attributes{};
    attributes.type = PERF_TYPE_HARDWARE;
    attributes.size = sizeof(attributes);
    attributes.config = config;
    attributes.disabled = 1;
    attributes.exclude_kernel = 1;
    attributes.exclude_hv = 1;
    attributes.read_format = PERF_FORMAT_GROUP;
    return static_cast<int>(
        syscall(SYS_perf_event_open, &attributes, 0, -1, group_fd, 0));
}

class CounterSet {
public:
    CounterSet() : cycles_(open_counter(PERF_COUNT_HW_CPU_CYCLES, -1)) {
        instructions_ = open_counter(PERF_COUNT_HW_INSTRUCTIONS, cycles_);
        cache_misses_ = open_counter(PERF_COUNT_HW_CACHE_MISSES, cycles_);
        branches_ = open_counter(PERF_COUNT_HW_BRANCH_INSTRUCTIONS, cycles_);
        branch_misses_ = open_counter(PERF_COUNT_HW_BRANCH_MISSES, cycles_);
    }

    ~CounterSet() {
        for (const int fd : descriptors()) {
            if (fd >= 0) close(fd);
        }
    }

    bool available() const {
        for (const int fd : descriptors()) {
            if (fd < 0) return false;
        }
        return true;
    }

    void start() const {
        running_ = available() &&
                   ioctl(cycles_, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP) == 0 &&
                   ioctl(cycles_, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) == 0;
    }

    Counters stop() const {
        Counters result;
        if (!running_) return result;
        ioctl(cycles_, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
        running_ = false;
        struct GroupRead {
            std::uint64_t count;
            std::uint64_t values[5];
        } values{};
        if (read(cycles_, &values, sizeof(values)) != sizeof(values) ||
            values.count != 5U) {
            return result;
        }
        result.cycles = static_cast<long long>(values.values[0]);
        result.instructions = static_cast<long long>(values.values[1]);
        result.cache_misses = static_cast<long long>(values.values[2]);
        result.branches = static_cast<long long>(values.values[3]);
        result.branch_misses = static_cast<long long>(values.values[4]);
        return result;
    }

private:
    std::vector<int> descriptors() const {
        return {cycles_, instructions_, cache_misses_, branches_, branch_misses_};
    }

    int cycles_;
    int instructions_ = -1;
    int cache_misses_ = -1;
    int branches_ = -1;
    int branch_misses_ = -1;
    mutable bool running_ = false;
};

Sample timed_call(CounterSet& counters,
                  Variant variant,
                  float* output,
                  std::uint64_t blocks) {
    counters.start();
    const auto start = Clock::now();
    const int status = invoke(variant, output, blocks);
    _mm_sfence();
    const auto stop = Clock::now();
    const Counters values = counters.stop();
    if (status != 0) {
        throw std::runtime_error(std::string(variant_name(variant)) +
                                 " returned " + std::to_string(status));
    }
    return {std::chrono::duration<double>(stop - start).count(), values};
}

double median(std::vector<double> values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2U;
    return values.size() % 2U != 0U
               ? values[middle]
               : 0.5 * (values[middle - 1U] + values[middle]);
}

std::pair<double, double> bootstrap_median_ci(const std::vector<double>& values) {
    if (values.empty()) return {NAN, NAN};
    std::uint64_t state = 0x8f3f73b5cf1c9ad1ULL;
    auto random = [&]() {
        state ^= state >> 12U;
        state ^= state << 25U;
        state ^= state >> 27U;
        return state * 2685821657736338717ULL;
    };
    std::vector<double> estimates;
    estimates.reserve(10000);
    std::vector<double> resample(values.size());
    for (int iteration = 0; iteration < 10000; ++iteration) {
        for (double& value : resample) {
            value = values[random() % values.size()];
        }
        estimates.push_back(median(resample));
    }
    std::sort(estimates.begin(), estimates.end());
    return {estimates[249], estimates[9749]};
}

std::string status_field(const char* field) {
    std::ifstream input("/proc/self/status");
    std::string line;
    const std::string prefix = std::string(field) + ":";
    while (std::getline(input, line)) {
        if (line.rfind(prefix, 0) == 0) {
            const std::size_t first = line.find_first_not_of(" \t", prefix.size());
            return first == std::string::npos ? "" : line.substr(first);
        }
    }
    return "unknown";
}

std::string cpu_model() {
    std::ifstream input("/proc/cpuinfo");
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("model name", 0) == 0) {
            const std::size_t separator = line.find(':');
            return separator == std::string::npos ? line : line.substr(separator + 2U);
        }
    }
    return "unknown";
}

void print_meta(const Options& options, bool counters_available) {
    std::cout << "META blocks=" << options.blocks
              << " values=" << options.blocks * SOBOL_BLOCK_SIZE
              << " bytes=" << options.blocks * SOBOL_BLOCK_SIZE * sizeof(float)
              << " warmup=" << options.warmup
              << " quartets=" << options.quartets
              << " pid=" << getpid()
              << " cpu=" << sched_getcpu()
              << " cpus_allowed=" << status_field("Cpus_allowed_list")
              << " mems_allowed=" << status_field("Mems_allowed_list")
              << " counters=" << (counters_available ? "available" : "unavailable")
              << " sfence_inside_timing=true"
              << " allocation_shared_between_variants=true\n"
              << "META cpu_model=" << cpu_model() << '\n'
              << "META harness_compiler=" << __VERSION__
              << " sdk_compiler=GCC_16.2.1_20260810\n"
              << "META sdk_header_sha256=" << kHeaderSha256
              << " sdk_library_sha256=" << kLibrarySha256 << '\n';
}

void print_raw(const char* phase,
               int quartet,
               int position,
               Variant variant,
               const Sample& sample,
               std::uint64_t bytes) {
    const double gibps = static_cast<double>(bytes) / sample.seconds /
                         static_cast<double>(1ULL << 30U);
    const double ipc = sample.counters.cycles > 0
                           ? static_cast<double>(sample.counters.instructions) /
                                 sample.counters.cycles
                           : NAN;
    std::cout << std::setprecision(17)
              << "RAW phase=" << phase
              << " quartet=" << quartet
              << " position=" << position
              << " variant=" << variant_name(variant)
              << " seconds=" << sample.seconds
              << " gibps=" << gibps
              << " cycles=" << sample.counters.cycles
              << " instructions=" << sample.counters.instructions
              << " ipc=" << ipc
              << " cache_misses=" << sample.counters.cache_misses
              << " branches=" << sample.counters.branches
              << " branch_misses=" << sample.counters.branch_misses << '\n';
}

void run_pair(const Options& options, float* output, CounterSet& counters) {
    const Variant a = parse_variant(options.a);
    const Variant b = parse_variant(options.b);
    if (is_clean(a) || is_clean(b)) {
        const auto setup_start = Clock::now();
        clean_gaussian::prepare_blocks(options.blocks);
        const auto setup_stop = Clock::now();
        std::cout << std::setprecision(17)
                  << "SETUP variant=clean_cubic blocks=" << options.blocks
                  << " seconds="
                  << std::chrono::duration<double>(setup_stop - setup_start).count()
                  << '\n';
    }

    for (int i = 0; i < options.warmup; ++i) {
        static_cast<void>(timed_call(counters, a, output, options.blocks));
        static_cast<void>(timed_call(counters, b, output, options.blocks));
    }

    const std::uint64_t bytes = options.blocks * SOBOL_BLOCK_SIZE * sizeof(float);
    std::vector<double> a_seconds;
    std::vector<double> b_seconds;
    std::vector<double> quartet_ratios;
    for (int quartet = 0; quartet < options.quartets; ++quartet) {
        const Variant order[4] = {
            quartet % 2 == 0 ? a : b,
            quartet % 2 == 0 ? b : a,
            quartet % 2 == 0 ? b : a,
            quartet % 2 == 0 ? a : b,
        };
        double quartet_a = 0.0;
        double quartet_b = 0.0;
        for (int position = 0; position < 4; ++position) {
            const Sample sample = timed_call(counters, order[position], output, options.blocks);
            print_raw("repeated", quartet, position, order[position], sample, bytes);
            if (order[position] == a) {
                a_seconds.push_back(sample.seconds);
                quartet_a += sample.seconds;
            } else {
                b_seconds.push_back(sample.seconds);
                quartet_b += sample.seconds;
            }
        }
        quartet_ratios.push_back(quartet_b / quartet_a);
    }

    const double median_a = median(a_seconds);
    const double median_b = median(b_seconds);
    const double speedup = median(quartet_ratios);
    const auto confidence = bootstrap_median_ci(quartet_ratios);
    std::cout << std::setprecision(17)
              << "SUMMARY a=" << variant_name(a)
              << " b=" << variant_name(b)
              << " samples_each=" << a_seconds.size()
              << " median_a_seconds=" << median_a
              << " median_b_seconds=" << median_b
              << " median_a_gibps=" << static_cast<double>(bytes) / median_a /
                                             static_cast<double>(1ULL << 30U)
              << " median_b_gibps=" << static_cast<double>(bytes) / median_b /
                                             static_cast<double>(1ULL << 30U)
              << " a_vs_b_speedup=" << speedup
              << " speedup_ci95_low=" << confidence.first
              << " speedup_ci95_high=" << confidence.second << '\n';
}

void run_single(const Options& options, float* output, CounterSet& counters) {
    const Variant variant = parse_variant(options.single);
    const std::uint64_t bytes = options.blocks * SOBOL_BLOCK_SIZE * sizeof(float);

    counters.start();
    const auto total_start = Clock::now();
    double setup_seconds = 0.0;
    if (is_clean(variant)) {
        const auto setup_start = Clock::now();
        clean_gaussian::prepare_blocks(options.blocks);
        const auto setup_stop = Clock::now();
        setup_seconds = std::chrono::duration<double>(setup_stop - setup_start).count();
    }
    const auto generation_start = Clock::now();
    const int status = invoke(variant, output, options.blocks);
    _mm_sfence();
    const auto total_stop = Clock::now();
    const Counters values = counters.stop();
    if (status != 0) {
        throw std::runtime_error(std::string(variant_name(variant)) +
                                 " returned " + std::to_string(status));
    }
    const double generation_seconds =
        std::chrono::duration<double>(total_stop - generation_start).count();
    const double total_seconds =
        std::chrono::duration<double>(total_stop - total_start).count();
    std::cout << std::setprecision(17)
              << "RAW phase=first_end_to_end"
              << " variant=" << variant_name(variant)
              << " setup_seconds=" << setup_seconds
              << " generation_seconds=" << generation_seconds
              << " total_seconds=" << total_seconds
              << " generation_gibps=" << static_cast<double>(bytes) /
                                                generation_seconds /
                                                static_cast<double>(1ULL << 30U)
              << " end_to_end_gibps=" << static_cast<double>(bytes) /
                                                total_seconds /
                                                static_cast<double>(1ULL << 30U)
              << " cycles=" << values.cycles
              << " instructions=" << values.instructions
              << " ipc=" << (values.cycles > 0
                                   ? static_cast<double>(values.instructions) / values.cycles
                                   : NAN)
              << " cache_misses=" << values.cache_misses
              << " branches=" << values.branches
              << " branch_misses=" << values.branch_misses << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (!clean_gaussian::avx512_supported()) {
            throw std::runtime_error("AVX-512 is required");
        }
        const std::uint64_t count = options.blocks * SOBOL_BLOCK_SIZE;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::runtime_error("allocation size overflow");
        }
        const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
        void* raw = nullptr;
        if (posix_memalign(&raw, 64, bytes) != 0) {
            throw std::runtime_error("posix_memalign failed");
        }
        auto* output = static_cast<float*>(raw);
        std::memset(output, 0, bytes);

        CounterSet counters;
        print_meta(options, counters.available());
        if (!options.single.empty()) {
            run_single(options, output, counters);
        } else {
            run_pair(options, output, counters);
        }

        volatile float checksum = output[0] + output[count / 2U] + output[count - 1U];
        std::cout << "CHECK checksum=" << checksum << '\n';
        std::free(raw);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
