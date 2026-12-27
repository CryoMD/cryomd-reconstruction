/// @file
/// @brief Dispatch to the backend explicitly requested by the caller.
#include "dispatch.hpp"
#include "reconstruct_cpu.hpp"
#include "reconstruct_cuda.hpp"
#include "average_cuda.hpp"
#include <algorithm>
#include <stdexcept>
#ifdef CRYOMD_HAS_CUDA
#include <cuda_runtime_api.h>
#include <string>
#endif

namespace cryomd::detail {
Volume reconstruct_selected(int threadsPerBlock, Backend backend, std::size_t size,
                            std::size_t particles, const LoadBatch& load) {
  if (backend == Backend::cpu) {
    if (threadsPerBlock != 0) throw std::invalid_argument("threadsPerBlock applies only to CUDA");
    return reconstruct_cpu(size, particles, load);
  }
  if (backend != Backend::cuda) throw std::invalid_argument("Unknown reconstruction backend");
#ifdef CRYOMD_HAS_CUDA
  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("CUDA backend unavailable: ") +
                             cudaGetErrorString(status));
  if (count == 0) throw std::runtime_error("CUDA backend unavailable: no visible CUDA devices");
  return reconstruct_cuda(size, particles, load, threadsPerBlock);
#else
  throw std::runtime_error("CUDA backend unavailable: this library was built without CUDA support");
#endif
}
}  // namespace cryomd::detail

bool cryomd::cuda_available() {
#ifdef CRYOMD_HAS_CUDA
  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) return false;
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  constexpr std::size_t n = 4;
  detail::reconstruct_cuda(n, 1, [](std::size_t, std::size_t, float* image, detail::Pose* pose) {
    std::fill_n(image, n * n, 1.0f);
    *pose = {{1, 0, 0}, {0, 1, 0}, 0, 0};
  });
  detail::average_cuda(n, 1, [](std::size_t, float* volume, double* matrix) {
    std::fill_n(volume, n * n * n, 1.0f);
    std::fill_n(matrix, 12, 0.0);
    matrix[0] = matrix[5] = matrix[10] = 1.0;
  });
  return true;
#else
  return false;
#endif
}
