#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace scheduled_sobol {

struct direction_spec {
    uint32_t degree{};
    uint32_t coefficient{};
    std::vector<uint32_t> initial;
};

std::array<uint32_t, 32> first_coordinate_directions();
std::array<uint32_t, 32> make_directions(const direction_spec &spec);

class alignas(64) generator {
public:
    explicit generator(const std::array<uint32_t, 32> &directions);

    bool generate(float *output, uint64_t count);
    bool generate(double *output, uint64_t count);

    uint64_t index() const { return index_; }

private:
    static constexpr uint32_t block_bits = 8;
    static constexpr uint32_t block_size = 1u << block_bits;

    alignas(64) std::array<uint32_t, 32> directions_{};
    alignas(64) std::array<uint32_t, block_size> schedule_{};
    uint64_t index_{};
    uint32_t state_{};

    void advance();

    template <bool Streaming>
    void generate_blocks(float *&output, uint64_t &count);

    template <bool Streaming>
    void generate_blocks(double *&output, uint64_t &count);
};

} // namespace scheduled_sobol
