/// @file
/// @brief CUDA subtomogram averaging.

#pragma once

#include "subtomogram_loader.hpp"

namespace cryomd::detail {

/// Stream volumes into a GPU spline-resampled mean.
/// Each volume is uploaded once; the spline coefficients and running sum stay on the device.
/// @param n Positive side length of each cubic volume, in voxels.
/// @param count Positive number of selected volumes.
/// @param load Synchronously writes one input volume and its output-to-input affine map.
/// @param threadsPerBlock Threads per kernel block, or zero to use 128.
/// @throws std::invalid_argument If the block size is negative or exceeds the active device limit.
/// @return Centered, equally weighted mean in x-fastest storage order.
/// @throws std::invalid_argument If either extent or count is zero.
/// @throws std::length_error If the coefficient array size overflows.
Volume average_cuda(std::size_t n, std::size_t count, const LoadSubtomogram& load,
                    int threadsPerBlock = 128);

}  // namespace cryomd::detail
