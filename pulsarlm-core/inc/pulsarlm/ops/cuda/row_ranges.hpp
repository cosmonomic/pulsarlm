#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief Queues on the current stream one kernel that copies ranges of rows of a table into a new tensor, range
 * after range.
 *
 * Range k takes data[offsets[k] .. offsets[k + 1]) and contains the entries of row rows[k] of table from column
 * columns[k] on.
 *
 * @param table int64 or int32 [table rows, table columns] on the device.
 * @param rows int32 [ranges] on the device, the row of table of each range.
 * @param columns int32 [ranges] on the device, the first column of each range.
 * @param offsets int32 [ranges + 1] on the device, ascending from 0.
 * @param capacity The number of entries of data.
 * @pre Every range lies inside its row of table.
 * @pre offsets[ranges] is at most capacity.
 * @return data, [capacity] on the device with the dtype of table. The entries from offsets[ranges] on have undefined
 * contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous, or when capacity is
 * negative.
 */
at::Tensor gather_row_ranges(
    const at::Tensor& table,
    const at::Tensor& rows,
    const at::Tensor& columns,
    const at::Tensor& offsets,
    std::int64_t capacity
);

}  // namespace pulsarlm::ops::cuda
