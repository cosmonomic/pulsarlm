#pragma once

#include <cstdint>
#include <type_traits>

#include <cuda_runtime.h>

#include "pulsarlm/ops/cuda/mma.cuh"
#include "pulsarlm/ops/cuda/shared_memory_layout.cuh"

// Shared m16n8k16 tensor-core attention tiles for the sm_120 paged-attention
// kernels (decode + prefill). Both GEMMs run on the bf16/fp16 MMA in mma.cuh
// with fp32 accumulate. With float tiles, both GEMMs run as fp32 FMAs, and each
// lane computes the same output elements as in the MMA layout below.
//
// Fragment/tile layout invariants (do not reorder the register pairings; they
// encode the m16n8k16 operand layout):
//   * MMA C/A/B operand element ownership for lane L: gid=L>>2, tg=L&3.
//     C[r,c]: r in {gid, gid+8}, c in {tg*2, tg*2+1}.
//   * ldmatrix.x4 loads a 16x16 shared tile as 4 quadrants ordered
//     (rows0-7,cols0-7),(rows8-15,cols0-7),(rows0-7,cols8-15),(rows8-15,cols8-15).
//     Lane L addresses row (L&7) of quadrant (L>>3): row=((quad&1)*8+rin),
//     col-base=((quad>>1)*8).
//   * QKᵀ: A=Q (non-trans), B=K (non-trans, K stored [key][d]); the 16-wide K
//     contraction for keys 0-7 is regs {kf0,kf2}, keys 8-15 is {kf1,kf3}.
//   * PV: A=P (non-trans), B=V loaded ldmatrix.trans (V stored [key][dim]); the
//     dim N-slice 0-7 is regs {vb0,vb1}, dim 8-15 is {vb2,vb3}.
//   * All ldmatrix row addresses are 8-element (16-byte) aligned: head_dim and
//     key_tile are multiples of 16, the col base is 0 or 8, and the caller's
//     tiles are declared __align__(16).
//
// key_tile is the key-tile width in keys. Decode streams one page per tile, so
// there it equals the page size; prefill may stream several pages per tile.

namespace pulsarlm::ops::cuda::attention {

// Asynchronous 16-byte global->shared staging. The copy takes no register and no
// store instruction of its own, so a warp that issues it runs on until it waits.
//
// Both addresses must be 16-byte aligned. src_bytes below 16 zero-fills the
// remainder, which is how a key page's tail past the end of a sequence is cleared.
// Ordering is by committed GROUP: cp_async_wait<N> returns once at most N of the
// most recently committed groups are still in flight, and every thread must commit
// the same number of groups for that count to mean the same thing across the CTA.
// A wait covers only the calling thread's copies, so a __syncthreads() still has to
// follow before another thread reads what it staged.
__device__ __forceinline__ void cp_async_16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(mma::cvta(dst)), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int n> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
}

// Offset of (row, col) in a tile of row_elems-element rows, permuted or not.
template <int row_elems, bool swizzle> __device__ __forceinline__ int tile_offset(int row, int col) {
    if constexpr (swizzle) {
        return cuda::kernel::swizzled_offset<row_elems>(row, col);
    }
    return row * row_elems + col;
}

// PV over the loaded tile with the running output held in registers:
// out = out * row_rescale[row] + sum_n sP[m][n] * sV[n][d]. Warp w owns dim slabs
// w, w + nwarps, ...; `out` holds pv_slab_accums entries per slab, slabs in
// ascending ds. Entry i of the slab at column base cb = ds*16 is, for gid = lane>>2
// and tg = lane&3, the (row, col) of the output tile
//   0:(gid, cb+tg*2)      1:(gid, cb+tg*2+1)
//   2:(gid+8, cb+tg*2)    3:(gid+8, cb+tg*2+1)
//   4:(gid, cb+8+tg*2)    5:(gid, cb+8+tg*2+1)
//   6:(gid+8, cb+8+tg*2)  7:(gid+8, cb+8+tg*2+1)
// and the caller reads it back with that same mapping. swizzle states that the
// caller staged sV through swizzled_offset; sP is built by this kernel's own
// scalar stores and is never swizzled. nwarps must be a compile-time constant so
// the slab loop unrolls and `out` stays in registers.
constexpr int pv_slab_accums = 8;

// Dim slabs one warp of an nwarps-warp CTA owns in tile_pv_registers.
template <int head_dim, int nwarps> __device__ constexpr int pv_slabs_per_warp() {
    return (head_dim / 16 + nwarps - 1) / nwarps;
}

/*!
 * @brief Adds to low and high the products of the float tile sP with the columns [column, column + 16) of the float
 * tile sV, with fp32 FMAs in key order, in the order of the accumulators of two m16n8k16 MMAs for this lane: low holds
 * the columns column + tg × 2 and column + tg × 2 + 1, high the same columns plus 8, each for the rows gid and gid + 8.
 */
template <int key_tile, int head_dim, bool swizzle>
__device__ __forceinline__ void
add_float_values(const float* sP, const float* sV, int column, float (&low)[4], float (&high)[4]) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tg = lane & 3;
#pragma unroll
    for (int key = 0; key < key_tile; key += 4) {
        const float4 low_row = *reinterpret_cast<const float4*>(&sP[gid * key_tile + key]);
        const float4 high_row = *reinterpret_cast<const float4*>(&sP[(gid + 8) * key_tile + key]);
        const float low_probabilities[4] = {low_row.x, low_row.y, low_row.z, low_row.w};
        const float high_probabilities[4] = {high_row.x, high_row.y, high_row.z, high_row.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 low_values = *reinterpret_cast<const float2*>(
                &sV[tile_offset<head_dim, swizzle>(key + j, column + tg * 2)]
            );
            const float2 high_values = *reinterpret_cast<const float2*>(
                &sV[tile_offset<head_dim, swizzle>(key + j, column + 8 + tg * 2)]
            );
            low[0] = fmaf(low_probabilities[j], low_values.x, low[0]);
            low[1] = fmaf(low_probabilities[j], low_values.y, low[1]);
            low[2] = fmaf(high_probabilities[j], low_values.x, low[2]);
            low[3] = fmaf(high_probabilities[j], low_values.y, low[3]);
            high[0] = fmaf(low_probabilities[j], high_values.x, high[0]);
            high[1] = fmaf(low_probabilities[j], high_values.y, high[1]);
            high[2] = fmaf(high_probabilities[j], high_values.x, high[2]);
            high[3] = fmaf(high_probabilities[j], high_values.y, high[3]);
        }
    }
}

template <typename scalar_type, int key_tile, int head_dim, bool bf16, int nwarps, bool swizzle = false>
__device__ __forceinline__ void
tile_pv_registers(const scalar_type* sP, const scalar_type* sV, const float* row_rescale, float* out, int warp) {
    constexpr int k_chunks = key_tile / 16;
    constexpr int dslab = head_dim / 16;

    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int quad = lane >> 3, rin = lane & 7;
    const int arow = (quad & 1) * 8 + rin, acol = (quad >> 1) * 8;

    constexpr bool tensor_cores = !std::is_same_v<scalar_type, float>;
    [[maybe_unused]] uint32_t pa[k_chunks][4];
    if constexpr (tensor_cores) {
#pragma unroll
        for (int kc = 0; kc < k_chunks; ++kc) {
            mma::ldmatrix_x4(pa[kc], &sP[arow * key_tile + kc * 16 + acol]);
        }
    }

    const float rescale_low = row_rescale[gid], rescale_high = row_rescale[gid + 8];

#pragma unroll
    for (int slab = 0; slab < pv_slabs_per_warp<head_dim, nwarps>(); ++slab) {
        const int ds = warp + slab * nwarps;
        if (ds >= dslab) {
            break;
        }
        float of0[4] = {0, 0, 0, 0}, of1[4] = {0, 0, 0, 0};
        if constexpr (tensor_cores) {
#pragma unroll
            for (int kc = 0; kc < k_chunks; ++kc) {
                uint32_t vb[4];
                mma::ldmatrix_x4_trans(vb, &sV[tile_offset<head_dim, swizzle>(kc * 16 + arow, ds * 16 + acol)]);
                uint32_t b0[2] = {vb[0], vb[1]};  // dims ds*16+0..7
                uint32_t b1[2] = {vb[2], vb[3]};  // dims ds*16+8..15
                mma::mma_m16n8k16<bf16>(of0, pa[kc], b0, of0);
                mma::mma_m16n8k16<bf16>(of1, pa[kc], b1, of1);
            }
        } else {
            add_float_values<key_tile, head_dim, swizzle>(sP, sV, ds * 16, of0, of1);
        }
        float* acc = out + slab * pv_slab_accums;
        acc[0] = __fadd_rn(__fmul_rn(acc[0], rescale_low), of0[0]);
        acc[1] = __fadd_rn(__fmul_rn(acc[1], rescale_low), of0[1]);
        acc[2] = __fadd_rn(__fmul_rn(acc[2], rescale_high), of0[2]);
        acc[3] = __fadd_rn(__fmul_rn(acc[3], rescale_high), of0[3]);
        acc[4] = __fadd_rn(__fmul_rn(acc[4], rescale_low), of1[0]);
        acc[5] = __fadd_rn(__fmul_rn(acc[5], rescale_low), of1[1]);
        acc[6] = __fadd_rn(__fmul_rn(acc[6], rescale_high), of1[2]);
        acc[7] = __fadd_rn(__fmul_rn(acc[7], rescale_high), of1[3]);
    }
}

template <int head_dim, int nwarps, typename Fn>
__device__ __forceinline__ void for_each_pv_register(const float* out, int warp, Fn&& fn) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tg = lane & 3;
#pragma unroll
    for (int slab = 0; slab < pv_slabs_per_warp<head_dim, nwarps>(); ++slab) {
        const int ds = warp + slab * nwarps;
        if (ds >= head_dim / 16) {
            break;
        }
        const int cb = ds * 16;
        const float* acc = out + slab * pv_slab_accums;
        fn(gid, cb + tg * 2 + 0, acc[0]);
        fn(gid, cb + tg * 2 + 1, acc[1]);
        fn(gid + 8, cb + tg * 2 + 0, acc[2]);
        fn(gid + 8, cb + tg * 2 + 1, acc[3]);
        fn(gid, cb + 8 + tg * 2 + 0, acc[4]);
        fn(gid, cb + 8 + tg * 2 + 1, acc[5]);
        fn(gid + 8, cb + 8 + tg * 2 + 0, acc[6]);
        fn(gid + 8, cb + 8 + tg * 2 + 1, acc[7]);
    }
}

}  // namespace pulsarlm::ops::cuda::attention
