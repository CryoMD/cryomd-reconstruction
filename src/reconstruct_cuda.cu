/// @file
/// @brief Batched CUDA Fourier gridding and inverse transformation with cuFFT.
#include "reconstruct_cuda.hpp"
#include "cuda_launch.hpp"
#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace cryomd::detail {
namespace {

/// @brief Throw a runtime error identifying the failed CUDA operation.
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

/// @brief Throw a runtime error identifying the failed cuFFT operation and status.
void check(cufftResult status, const char* operation) {
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuFFT error " + std::to_string(status));
}

/// @brief Own a contiguous allocation on the current CUDA device.
template<class T>
struct DeviceBuffer {
    /// @brief Device pointer to the first element.
    T* data = nullptr;
    /// @brief Allocate count elements, checking the byte count for overflow.
    explicit DeviceBuffer(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::length_error("CUDA buffer size overflow");
        check(cudaMalloc(&data, count * sizeof(T)), "allocate CUDA buffer");
    }
    /// @brief Disable copying to preserve sole ownership of the allocation.
    DeviceBuffer(const DeviceBuffer&) = delete;
    /// @brief Release device storage.
    ~DeviceBuffer() { cudaFree(data); }
};

/// @brief Owns a cuFFT plan initialized through its native handle.
struct Plan {
    /// @brief Native cuFFT handle, zero until initialized.
    cufftHandle handle{};
    /// @brief Start with an empty handle.
    Plan() = default;
    /// @brief Disable copying to preserve sole ownership of the handle.
    Plan(const Plan&) = delete;
    /// @brief Release the initialized cuFFT plan and its workspace.
    ~Plan() { if (handle) cufftDestroy(handle); }
};

/// @brief Return this thread’s first logical work index.
__device__ size_t start() { return size_t(blockIdx.x) * blockDim.x + threadIdx.x; }
/// @brief Return the distance between indices processed by this thread.
__device__ size_t stride() { return size_t(gridDim.x) * blockDim.x; }
/// @brief Map a signed grid coordinate in [-m, m) to an FFT array index.
__device__ int wrap(int k, int m) { return k < 0 ? k + m : k; }

/// @brief Move the image center to FFT index zero, pad each image to twice its width, and clear unused batch slots.
__global__ void prepare(const float* images, float* padded, int n, int batch, size_t total) {
    const int m = 2 * n;
    for (size_t i = start(); i < total; i += stride()) {
        int x = i % m, y = (i / m) % m;
        const int b = i / (size_t(m) * m);
        // Move index zero of the FFT to the image center; positions outside the image supply the padding.
        x = (x < n ? x : x - m) + n / 2;
        y = (y < n ? y : y - m) + n / 2;
        padded[i] = (b < batch && x >= 0 && x < n && y >= 0 && y < n)
                  ? images[(size_t(b) * n + y) * n + x] : 0.0f;
    }
}

/// @brief Undo detector displacements and atomically accumulate rotated slices and trilinear weights.
__global__ void insert(const cufftComplex* slices, const Pose* poses, int m, size_t total,
                       cufftComplex* sums, float* weights) {
    const int half = m / 2;
    const int width = half + 1;
    // Visit both detector frequency signs so that gridding crosses the packed
    // volume boundary at x=0 exactly as it would on a full complex grid.
    for (size_t i = start(); i < total; i += stride()) {
        int u = i % m, v = (i / m) % m;
        const int b = i / (size_t(m) * m);
        if (u >= half) u -= m;
        if (v >= half) v -= m;
        if (u*u + v*v >= half*half) continue;
        // cuFFT stores only u >= 0. For a negative u, read (-u,-v) and conjugate it.
        const bool conjugate = u < 0;
        const int y = wrap(conjugate ? -v : v, m);
        cufftComplex f = slices[(size_t(b) * m + y) * width + abs(u)];
        if (conjugate) f.y = -f.y;

        const Pose p = poses[b];
        float s, c;
        // Undo the observed shift with a positive phase. Whole turns do not change the coefficient.
        const double cycles = (double(u) * p.dx + double(v) * p.dy) / m;
        sincospif(float(2 * (cycles - nearbyint(cycles))), &s, &c);
        const float re = f.x * c - f.y * s;
        const float im = f.x * s + f.y * c;
        // Rotate the detector frequency into the volume and locate the lower corner of its grid cell.
        int base[3];
        float frac[3];
        for (int d = 0; d < 3; ++d) {
            const float k = u * p.row0[d] + v * p.row1[d];
            base[d] = __float2int_rd(k);
            frac[d] = k - base[d];
        }
        for (int z = 0; z < 2; ++z) {
            const int iz = wrap(base[2] + z, m);
            for (int yy = 0; yy < 2; ++yy) {
                const int iy = wrap(base[1] + yy, m);
                const float wyz = (z ? frac[2] : 1 - frac[2]) * (yy ? frac[1] : 1 - frac[1]);
                for (int x = 0; x < 2; ++x) {
                    const int ix = base[0] + x;
                    // The Nyquist face is zeroed, avoiding alias ambiguity.
                    if (ix < 0 || ix >= half) continue;
                    const float w = wyz * (x ? frac[0] : 1 - frac[0]);
                    if (w == 0) continue;
                    const size_t j = (size_t(iz) * m + iy) * width + ix;
                    // Different slice samples can hit the same corner. Atomics preserve every contribution.
                    atomicAdd(&sums[j].x, w * re);
                    atomicAdd(&sums[j].y, w * im);
                    atomicAdd(weights + j, w);
                }
            }
        }
    }
}

/// @brief Normalize the open Nyquist sphere and enforce Hermitian symmetry on the x=0 plane.
__global__ void normalize(cufftComplex* sums, const float* weights, int m, size_t total) {
    const int half = m / 2;
    const int width = half + 1;
    for (size_t i = start(); i < total; i += stride()) {
        const int x = i % width;
        int y = (i / width) % m, z = i / (size_t(width) * m);
        if (y >= half) y -= m;
        if (z >= half) z -= m;
        if (x*x + y*y + z*z >= half*half) {
            sums[i] = {};
            continue;
        }
        size_t mirror = i;
        if (x == 0) {
            mirror = (size_t(wrap(-z, m)) * m + wrap(-y, m)) * width;
            // One thread combines the two raw sums and weights, then writes both conjugate values.
            if (i > mirror) continue;
        }
        cufftComplex f = sums[i];
        float w = weights[i];
        if (x == 0) {
            const auto other = sums[mirror];
            f.x += other.x;
            f.y -= other.y;
            w += weights[mirror];
        }
        f = w > 0 ? cufftComplex{f.x / w, f.y / w} : cufftComplex{};
        sums[i] = f;
        if (mirror != i) sums[mirror] = {f.x, -f.y};
    }
}

/// @brief Evaluate the one-dimensional triangular gridding kernel response at spatial coordinate k.
__device__ float sinc_squared(int k, int m) {
    if (k == 0) return 1.0f;
    const float t = float(k) / m;
    const float sinc = sinpif(t) / (3.14159265358979323846f * t);
    return sinc * sinc;
}

/// @brief Extract the centered output cube and correct for the inverse FFT scale and gridding response.
__global__ void crop(const float* padded, float* output, int n, size_t total) {
    const int m = 2 * n;
    for (size_t i = start(); i < total; i += stride()) {
        const int x = int(i % n) - n / 2;
        const int y = int((i / n) % n) - n / 2;
        const int z = int(i / (size_t(n) * n)) - n / 2;
        const size_t j = (size_t(wrap(z, m)) * m + wrap(y, m)) * m + wrap(x, m);
        // Undo the attenuation from trilinear gridding and the unscaled m³ inverse transform.
        const float response = sinc_squared(x,m) * sinc_squared(y,m) * sinc_squared(z,m);
        output[i] = padded[j] / ((float(m) * m * m) * response);
    }
}
} // namespace

Volume reconstruct_cuda(std::size_t n, std::size_t particles, const LoadBatch& load,
                        int threadsPerBlock) {
    if (!n || !particles) throw std::invalid_argument("reconstruction requires nonempty input");
    // Batched cuFFT uses int for transform distances. Also bounds squared
    // frequency radii in kernels and all cubic size_t arithmetic on Linux x86-64.
    if (n > size_t(std::sqrt(double(INT_MAX))) / 2)
        throw std::length_error("image too large for batched cuFFT");
    const int threads = cuda_launch::threads(threadsPerBlock, 256);
    const int m = static_cast<int>(2*n);
    const size_t plane = size_t(m) * m;
    const size_t half_plane = size_t(m) * (m / 2 + 1);
    const size_t grid = half_plane * m;
    const size_t voxels = n*n*n;
    DeviceBuffer<cufftComplex> sums(grid);
    {
        DeviceBuffer<float> weights(grid);
        check(cudaMemset(sums.data, 0, grid * sizeof(cufftComplex)), "clear Fourier volume");
        check(cudaMemset(weights.data, 0, grid * sizeof(float)), "clear sampling weights");
        // Keep the Fourier grid resident. Limit the temporary image buffers to about 64 MiB per batch.
        const size_t bytes_per_particle = (n*n + plane) * sizeof(float) + half_plane * sizeof(cufftComplex);
        const size_t batch = std::min({particles, size_t(32),
                                      std::max<size_t>(1, (64u << 20) / bytes_per_particle)});
        DeviceBuffer<float> images(batch*n*n), padded(batch*plane);
        DeviceBuffer<cufftComplex> slices(batch*half_plane);
        DeviceBuffer<Pose> poses(batch);
        std::vector<float> host(batch*n*n);
        std::vector<Pose> host_poses(batch);
        int dims[2]{m, m};
        Plan fft;
        check(cufftPlanMany(&fft.handle, 2, dims, nullptr, 1, static_cast<int>(plane),
                            nullptr, 1, static_cast<int>(half_plane), CUFFT_R2C, static_cast<int>(batch)),
              "plan batched image FFT");
        for (size_t first = 0; first < particles;) {
            const size_t count = std::min(batch, particles-first);
            load(first, count, host.data(), host_poses.data());
            check(cudaMemcpy(images.data, host.data(), count*n*n*sizeof(float), cudaMemcpyHostToDevice),
                  "upload images");
            check(cudaMemcpy(poses.data, host_poses.data(), count*sizeof(Pose), cudaMemcpyHostToDevice),
                  "upload poses");
            // The FFT plan always transforms a full batch; prepare zeros unused slots in the last one.
            prepare<<<cuda_launch::blocks(batch*plane, threads), threads>>>(images.data, padded.data, n, count, batch*plane);
            check(cudaGetLastError(), "center projections");
            check(cufftExecR2C(fft.handle, padded.data, slices.data), "transform projections");
            insert<<<cuda_launch::blocks(count*plane, threads), threads>>>(slices.data, poses.data, m, count*plane, sums.data, weights.data);
            check(cudaGetLastError(), "grid projections");
            first += count;
        }
        normalize<<<cuda_launch::blocks(grid, threads), threads>>>(sums.data, weights.data, m, grid);
        check(cudaGetLastError(), "normalize Fourier volume");
    }
    DeviceBuffer<float> real(plane*m), cropped(voxels);
    Plan inverse;
    check(cufftPlan3d(&inverse.handle, m, m, m, CUFFT_C2R), "plan inverse volume FFT");
    check(cufftExecC2R(inverse.handle, sums.data, real.data), "transform volume");
    crop<<<cuda_launch::blocks(voxels, threads), threads>>>(real.data, cropped.data, n, voxels);
    check(cudaGetLastError(), "correct and crop volume");
    Volume out{n, std::vector<float>(voxels)};
    check(cudaMemcpy(out.voxels.data(), cropped.data, voxels*sizeof(float), cudaMemcpyDeviceToHost),
          "download reconstructed volume");
    return out;
}
} // namespace cryomd::detail
