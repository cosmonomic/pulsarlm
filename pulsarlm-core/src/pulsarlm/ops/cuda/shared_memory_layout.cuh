#pragma once

namespace pulsarlm::ops::cuda::kernel {

/*!
 * @return The offset of element (row, col) in a shared tile of row_elems elements per row, with the 8-element chunk
 * index of col XOR-ed with the low 3 bits of row.
 *
 * In a row-major tile of 2-byte elements, the 8 rows that an ldmatrix quadrant addresses at one chunk index start on
 * the same bank. The permutation places these 8 addresses in 8 different 16-byte chunks of one 128-byte bank period.
 * The staging stores and the loads of a tile both use swizzled_offset.
 * @pre row_elems is a multiple of 64, so that the permuted chunk lies in the row.
 */
template <int row_elems> __device__ __forceinline__ int swizzled_offset(int row, int col) {
    static_assert(row_elems % 64 == 0, "the swizzle needs at least 8 chunks per row");
    constexpr int chunk_elems = 8;
    return row * row_elems + ((col / chunk_elems) ^ (row & 7)) * chunk_elems + col % chunk_elems;
}

}  // namespace pulsarlm::ops::cuda::kernel
