/// @file
/// @brief CUDA spline prefiltering, resampling, and accumulation of one subtomogram at a time.
#include <cuda_runtime.h>
#include "average_cuda.hpp"
#include "cuda_launch.hpp"
#include "average_spline.hpp"
#include <algorithm>
#include <memory>
#include <string>

namespace cryomd::detail {
namespace {
/// Identify the CUDA operation that failed.
void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

/// Allocate a device array with automatic cleanup on exceptions.
template <class T>
auto allocate(std::size_t count) {
  T* p = nullptr;
  check(cudaMalloc(&p, count * sizeof(T)), "allocate subtomogram buffer");
  return std::unique_ptr<T, decltype(&cudaFree)>(p, &cudaFree);
}

/// Assign each thread its first voxel or spline line.
__device__ std::size_t first() { return std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; }
/// Advance to the same lane in the next group of elements.
__device__ std::size_t step() { return std::size_t(gridDim.x) * blockDim.x; }

/// Convert input samples to coefficients, or accumulate them directly for an identity map.
__global__ void prepare(const float* input, double* coeff, double* sum, bool identity,
                        std::size_t voxels) {
  for (auto i = first(); i < voxels; i += step()) {
    // An aligned volume can contribute its original samples directly, without spline filtering.
    if (identity)
      sum[i] += input[i];
    else
      coeff[i] = input[i];
  }
}

/// Apply one axis of the separable spline coefficient solve, one thread per line.
__global__ void filter(double* coeff, const double* inverse, int n, std::size_t stride) {
  // The solve along one line is sequential; different lines along the same axis are independent.
  for (auto line = first(); line < std::size_t(n) * n; line += step())
    spline::filter_line(coeff, inverse, n, stride, line);
}

/// Accumulate interpolated samples into their respective output voxels.
__global__ void accumulate(const double* coeff, double* sum, spline::Transform t, int n,
                           std::size_t voxels) {
  // Each output voxel has one writer per volume. Successive volumes accumulate in stream order.
  for (auto i = first(); i < voxels; i += step()) sum[i] += spline::sample(coeff, t, n, i);
}

/// Convert double sums into single-precision means before transfer to the host.
__global__ void finish(const double* sum, float* output, std::size_t count, std::size_t voxels) {
  for (auto i = first(); i < voxels; i += step()) output[i] = static_cast<float>(sum[i] / count);
}
}  // namespace

Volume average_cuda(std::size_t n, std::size_t count, const LoadSubtomogram& load,
                    int threadsPerBlock) {
  const auto voxels = spline::voxel_count(n, count);
  const int threads = cuda_launch::threads(threadsPerBlock, 128);
  std::vector<float> host(voxels);
  auto input = allocate<float>(voxels);
  auto coeff = allocate<double>(voxels);
  auto sum = allocate<double>(voxels);
  auto inverse = allocate<double>(n);
  // All volumes have the same side length, so each spline solve can reuse these pivots.
  const auto pivots = spline::pivots(static_cast<int>(n));
  check(cudaMemcpy(inverse.get(), pivots.data(), n * sizeof(double), cudaMemcpyHostToDevice),
        "upload spline pivots");
  check(cudaMemset(sum.get(), 0, voxels * sizeof(double)), "clear average");
  for (std::size_t particle = 0; particle < count; ++particle) {
    double matrix[12];
    load(particle, host.data(), matrix);
    const auto t = spline::periodic_transform(matrix, n);
    const bool identity = spline::identity(t);
    check(cudaMemcpy(input.get(), host.data(), voxels * sizeof(float), cudaMemcpyHostToDevice),
          "upload subtomogram");
    prepare<<<cuda_launch::blocks(voxels, threads), threads>>>(input.get(), coeff.get(), sum.get(),
                                                               identity, voxels);
    check(cudaGetLastError(), "prepare subtomogram");
    if (identity) continue;
    // Filter x, then y, then z in place. In x-fastest storage their strides are 1, n and n².
    for (auto stride : {std::size_t{1}, n, n * n}) {
      filter<<<cuda_launch::blocks(n * n, threads), threads>>>(coeff.get(), inverse.get(), n,
                                                               stride);
      check(cudaGetLastError(), "prefilter spline lines");
    }
    accumulate<<<cuda_launch::blocks(voxels, threads), threads>>>(coeff.get(), sum.get(), t, n,
                                                                  voxels);
    check(cudaGetLastError(), "accumulate aligned subtomogram");
  }
  // Reuse the input buffer for the float mean so only the finished map is downloaded.
  finish<<<cuda_launch::blocks(voxels, threads), threads>>>(sum.get(), input.get(), count, voxels);
  check(cudaGetLastError(), "normalize subtomogram mean");
  check(cudaMemcpy(host.data(), input.get(), voxels * sizeof(float), cudaMemcpyDeviceToHost),
        "download subtomogram mean");
  return {n, std::move(host)};
}
}  // namespace cryomd::detail
