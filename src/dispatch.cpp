/// @file
/// @brief Dispatch to the backend explicitly requested by the caller.
#include "internal.hpp"
#include <stdexcept>
#ifdef CRYOMD_HAS_CUDA
#include <cuda_runtime_api.h>
#include <string>
#endif

namespace cryomd::detail {
Volume reconstruct_selected(Backend backend, std::size_t size, std::size_t particles, const LoadBatch& load) {
    if (backend == Backend::cpu) return reconstruct_cpu(size, particles, load);
    if (backend != Backend::cuda) throw std::invalid_argument("Unknown reconstruction backend");
#ifdef CRYOMD_HAS_CUDA
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA backend unavailable: ") + cudaGetErrorString(status));
    if (count == 0) throw std::runtime_error("CUDA backend unavailable: no visible CUDA devices");
    return reconstruct_gpu(size, particles, load);
#else
    throw std::runtime_error("CUDA backend unavailable: this library was built without CUDA support");
#endif
}
}
