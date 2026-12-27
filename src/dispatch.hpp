/// @file
/// @brief Projection reconstruction dispatch.

#pragma once

#include "projection_batch.hpp"

namespace cryomd::detail {

/// @brief Dispatch to the requested backend or throw if unavailable.
/// @param size Positive number of pixels per image side.
/// @param particles Number of selected particles, including repeated selections.
/// @param load Callback reading only the requested range.
/// @return Centered cubic volume after weight normalization and gridding correction.
/// @param threadsPerBlock CUDA threads per block, or zero for the backend default.
/// @param backend Required execution backend.
Volume reconstruct_selected(int threadsPerBlock, Backend backend, std::size_t size,
                            std::size_t particles, const LoadBatch& load);

}  // namespace cryomd::detail
