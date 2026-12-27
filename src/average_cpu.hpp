/// @file
/// @brief CPU subtomogram averaging.

#pragma once

#include "subtomogram_loader.hpp"

namespace cryomd::detail {

/// Stream volumes into a CPU spline-resampled mean.
/// @param n Positive side length of each cubic volume, in voxels.
/// @param count Positive number of selected volumes.
/// @param load Synchronously writes one input volume and its output-to-input affine map.
/// @return Centered, equally weighted mean in x-fastest storage order.
/// @throws std::invalid_argument If either extent or count is zero.
/// @throws std::length_error If the coefficient array size overflows.
Volume average_cpu(std::size_t n, std::size_t count, const LoadSubtomogram& load);

}  // namespace cryomd::detail
