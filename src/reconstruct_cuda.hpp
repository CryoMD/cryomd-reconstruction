/// @file
/// @brief CUDA projection reconstruction.

#pragma once

#include "projection_batch.hpp"

namespace cryomd::detail {

/// @brief Transform batches using cuFFT and accumulate the half-complex grid on the GPU.
/// The Fourier grid spans all batches; cuFFT manages the thread layout of its own transforms.
/// @param size Positive side length of each square detector image, in pixels.
/// @param particles Positive number of images in selection order.
/// @param load Supplies pixels and poses for each requested batch.
/// @throws std::length_error If the image exceeds the supported transform dimensions.
/// @param threadsPerBlock Threads per kernel block, or zero to use 256.
/// @throws std::invalid_argument If the block size is negative or exceeds the active device limit.
/// @return Centered cubic density map.
Volume reconstruct_cuda(std::size_t size, std::size_t particles, const LoadBatch& load,
                        int threadsPerBlock = 256);

}  // namespace cryomd::detail
