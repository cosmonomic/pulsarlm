#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief Queues on the current stream one kernel that copies each block into a new tensor, block after block.
 *
 * @param block_ptrs int64 [blocks] on the device, the start of each block.
 * @param data_offsets int64 [blocks + 1] on the device, ascending from 0; block i takes
 * data[data_offsets[i] .. data_offsets[i + 1]).
 * @param total_bytes data_offsets[blocks].
 * @pre Every block pointer and every data offset is a multiple of 16 bytes.
 * @return data, uint8 [total_bytes] on the device.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous, or when total_bytes is
 * negative.
 */
at::Tensor pack_blocks(const at::Tensor& block_ptrs, const at::Tensor& data_offsets, std::int64_t total_bytes);

/*!
 * @brief Queues on the current stream one kernel that copies data into the blocks, the inverse of pack_blocks.
 *
 * @param data uint8 [data_offsets[blocks]] on the device.
 * @param block_ptrs int64 [blocks] on the device, the start of each block.
 * @param data_offsets int64 [blocks + 1] on the device, ascending from 0; block i takes
 * data[data_offsets[i] .. data_offsets[i + 1]).
 * @pre Every block pointer and every data offset is a multiple of 16 bytes.
 * @pre No two blocks overlap.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous, or when data does not
 * start at a multiple of 16 bytes.
 */
void unpack_blocks(const at::Tensor& data, const at::Tensor& block_ptrs, const at::Tensor& data_offsets);

}  // namespace pulsarlm::ops::cuda
