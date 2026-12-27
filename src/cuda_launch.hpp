/// @file
/// @brief One-dimensional CUDA launch geometry shared by both GPU backends.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace cryomd::detail::cuda_launch {
/// Select the backend default or check an explicit thread count against the active device.
/// @param requested Per-call override, or zero to use the default.
/// @param defaultThreads Positive block size chosen by the backend.
/// @return Number of threads to use in each block.
/// @throws std::invalid_argument For a negative or oversized override.
/// @throws std::runtime_error If querying the current device fails.
inline int threads(int requested, int defaultThreads) {
    if (requested == 0) return defaultThreads;
    if (requested < 0) throw std::invalid_argument("threadsPerBlock must be nonnegative");

    // The limit belongs to the current device, which may differ between calls.
    int device, maximum;
    auto status = cudaGetDevice(&device);
    if (status == cudaSuccess)
        status = cudaDeviceGetAttribute(&maximum, cudaDevAttrMaxThreadsPerBlock, device);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("query CUDA block size limit: ") + cudaGetErrorString(status));
    if (requested > maximum)
        throw std::invalid_argument("threadsPerBlock exceeds the active CUDA device limit");
    return requested;
}

/// Bound the number of blocks used to visit a nonempty grid-stride iteration space.
/// @param count Positive number of logical work items.
/// @param threads Validated positive thread count per block.
/// @return Number of blocks to launch.
inline int blocks(std::size_t count, int threads) {
    // Round up for a partial block. Above the cap each thread visits additional items.
    return static_cast<int>(std::min<std::size_t>(65535, 1 + (count - 1) / threads));
}
} // namespace cryomd::detail::cuda_launch
