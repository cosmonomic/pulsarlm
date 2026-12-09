#pragma once

#include <array>
#include <cstdint>

namespace pulsarlm::ops::testing {

/*!
 * @return The Philox4x32-10 words of counter under key, as curand_Philox4x32_10 computes them on the device.
 */
inline std::array<std::uint32_t, 4>
philox_4x32_10(std::array<std::uint32_t, 4> counter, std::array<std::uint32_t, 2> key) {
    constexpr std::uint64_t multiplier_0 = 0xD2511F53u;
    constexpr std::uint64_t multiplier_1 = 0xCD9E8D57u;
    constexpr std::uint32_t key_step_0 = 0x9E3779B9u;
    constexpr std::uint32_t key_step_1 = 0xBB67AE85u;
    for (unsigned round = 0; round < 10; round++) {
        const std::uint64_t product_0 = multiplier_0 * counter[0];
        const std::uint64_t product_1 = multiplier_1 * counter[2];
        counter = {
            static_cast<std::uint32_t>(product_1 >> 32) ^ counter[1] ^ key[0],
            static_cast<std::uint32_t>(product_1),
            static_cast<std::uint32_t>(product_0 >> 32) ^ counter[3] ^ key[1],
            static_cast<std::uint32_t>(product_0),
        };
        key[0] += key_step_0;
        key[1] += key_step_1;
    }
    return counter;
}

/*!
 * @return The four Philox words that a row with seed and count draws for the token ids 4 × quad to 4 × quad + 3 of
 * noise_stream.
 */
inline std::array<std::uint32_t, 4>
philox_draw(std::uint64_t seed, std::uint64_t count, std::uint32_t quad, std::uint32_t noise_stream) {
    return philox_4x32_10(
        {quad, noise_stream, static_cast<std::uint32_t>(count), static_cast<std::uint32_t>(count >> 32)},
        {static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)}
    );
}

/*!
 * @return The uniform in (0, 1) that the ops make from the Philox word bits.
 */
inline float open_uniform(std::uint32_t bits) {
    return (static_cast<float>(bits >> 9) + 0.5f) * 0x1.0p-23f;
}

}  // namespace pulsarlm::ops::testing
