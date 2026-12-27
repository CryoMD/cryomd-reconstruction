/// @file
/// @brief Single-precision FFTW reconstruction on a twice-oversampled Fourier
/// grid.
#include "reconstruct_cpu.hpp"

#include <fftw3.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <complex>
#include <mutex>
#include <numbers>
#include <stdexcept>

namespace cryomd::detail {
namespace {
/// @brief Complex Fourier coefficient with FFTW-compatible interleaved
/// components.
using Complex = std::complex<float>;

/// @brief Serializes FFTW plan creation and destruction within this library.
std::mutex planner_mutex;

/// @brief Owns an FFTW plan and releases it under the planner lock.
struct Plan {
  /// @brief Native plan bound to the buffers supplied at creation.
  fftwf_plan handle;
  /// @brief Invoke the FFTW planning function while holding the planner lock.
  template <class Factory>
  explicit Plan(Factory create) {
    std::lock_guard lock(planner_mutex);
    handle = create();
    if (!handle) throw std::runtime_error("FFTW plan creation failed");
  }
  /// @brief Disable copying to preserve sole ownership of the plan.
  Plan(const Plan&) = delete;
  /// @brief Destroy the plan while holding the planner lock.
  ~Plan() {
    std::lock_guard lock(planner_mutex);
    fftwf_destroy_plan(handle);
  }
};

/// @brief Expose contiguous complex coefficients in the representation required
/// by FFTW.
fftwf_complex* fft_data(std::vector<Complex>& values) {
  return reinterpret_cast<fftwf_complex*>(values.data());
}

/// @brief Map a signed grid coordinate in [-m, m) to an FFT array index.
int wrap(int k, int m) { return k < 0 ? k + m : k; }

/// @brief Undo the detector displacement and distribute one rotated central
/// slice across the packed grid.
void insert(const std::vector<Complex>& slice, const Pose& pose, int n,
            std::vector<Complex>& grid, std::vector<float>& weights) {
  const int m = 2 * n, width = n + 1;
  for (int v = 1 - n; v < n; ++v) {
    for (int u = 1 - n; u < n; ++u) {
      // On the padded grid, radius n is the detector Nyquist limit. Use the
      // open disk.
      if (u * u + v * v >= n * n) continue;
      // FFTW stores only u >= 0. For u < 0, recover F(u,v) as conj(F(-u,-v)).
      const int row = wrap(u < 0 ? -v : v, m);
      Complex value = slice[size_t(row) * width + std::abs(u)];
      if (u < 0) value = std::conj(value);
      // Undo the observed image shift with a positive Fourier phase, whole
      // cycles have no effect.
      const double cycles = (double(u) * pose.dx + double(v) * pose.dy) / m;
      const float phase =
          float(2 * std::numbers::pi * (cycles - std::nearbyint(cycles)));
      value *= Complex(std::cos(phase), std::sin(phase));

      // Rotate (u,v,0) into the volume frame. Split each coordinate into its
      // lower grid index and fractional offset.
      int base[3];
      float frac[3];
      for (int d = 0; d < 3; ++d) {
        const float k = u * pose.row0[d] + v * pose.row1[d];
        base[d] = static_cast<int>(std::floor(k));
        frac[d] = k - base[d];
      }
      // Distribute the sample to the eight corners of its grid cell using
      // trilinear weights.
      for (int z = 0; z < 2; ++z) {
        const int iz = wrap(base[2] + z, m);
        for (int y = 0; y < 2; ++y) {
          const int iy = wrap(base[1] + y, m);
          const float wyz =
              (z ? frac[2] : 1 - frac[2]) * (y ? frac[1] : 1 - frac[1]);
          for (int x = 0; x < 2; ++x) {
            const int ix = base[0] + x;
            // The packed volume stores nonnegative x; the Nyquist face stays
            // zero.
            if (ix < 0 || ix >= n) continue;
            const float w = wyz * (x ? frac[0] : 1 - frac[0]);
            if (w == 0) continue;
            const size_t j = (size_t(iz) * m + iy) * width + ix;
            // Track coverage so normalize() can divide the accumulated
            // coefficient by its total weight.
            weights[j] += w;
            grid[j] += w * value;
          }
        }
      }
    }
  }
}

/// @brief Apply the open Nyquist sphere cutoff, combine conjugate pairs on x=0,
/// and divide by sampling weight.
void normalize(std::vector<Complex>& grid, const std::vector<float>& weights,
               int n) {
  const int m = 2 * n, width = n + 1;
  for (int z = -n; z < n; ++z) {
    for (int y = -n; y < n; ++y) {
      const size_t row = (size_t(wrap(z, m)) * m + wrap(y, m)) * width;
      for (int x = 0; x < width; ++x) {
        const size_t i = row + x;
        // Clear frequencies on or outside the Nyquist sphere, including the x=n face.
        if (x * x + y * y + z * z >= n * n) {
          grid[i] = {};
          continue;
        }
        float w = weights[i];
        Complex f = grid[i];
        if (x == 0) {
          // At x=0 both (0,y,z) and its conjugate partner (0,-y,-z) are stored.
          const size_t j = (size_t(wrap(-z, m)) * m + wrap(-y, m)) * width;
          // Visit each pair once: combine the raw sums and weights before writing both values.
          if (i > j) continue;
          w += weights[j];
          // Conjugation puts both sums in the same phase convention and makes DC real when i == j.
          f += std::conj(grid[j]);
          grid[i] = w > 0 ? f / w : Complex{};
          grid[j] = std::conj(grid[i]);
        } else {
          // For x>0 the negative-x partner is implicit. Leave unsampled frequencies at zero.
          grid[i] = w > 0 ? f / w : Complex{};
        }
      }
    }
  }
}
}  // namespace

Volume reconstruct_cpu(std::size_t size, std::size_t particles,
                       const LoadBatch& load) {
  if (!size || !particles)
    throw std::invalid_argument("reconstruction requires nonempty input");
  if (size > size_t(std::sqrt(double(INT_MAX))) / 2)
    throw std::length_error("image too large for reconstruction");
  // Pad to twice the input width. A real FFT of width m stores m/2 + 1 complex x frequencies.
  const int n = static_cast<int>(size), m = 2 * n;
  const size_t plane = size_t(m) * m;
  const size_t half_plane = size_t(m) * (n + 1);
  std::vector<Complex> grid(half_plane * m);
  {
    std::vector<float> weights(grid.size()), padded(plane), image(size * size);
    std::vector<Complex> slice(half_plane);
    // Reuse one forward FFT plan and the same image buffers for every selected particle.
    Plan fft([&] {
      return fftwf_plan_dft_r2c_2d(m, m, padded.data(), fft_data(slice),
                                   FFTW_ESTIMATE);
    });
    for (size_t i = 0; i < particles; ++i) {
      Pose pose;
      load(i, 1, image.data(), &pose);
      // Move the image center to FFT index zero. Negative coordinates wrap to the far edge;
      // the gap between the two occupied regions stays zero along each axis.
      std::fill(padded.begin(), padded.end(), 0.0f);
      for (int y = 0; y < n; ++y) {
        const size_t row = size_t(wrap(y - n / 2, m)) * m;
        for (int x = 0; x < n; ++x)
          padded[row + wrap(x - n / 2, m)] = image[size_t(y) * n + x];
      }
      fftwf_execute(fft.handle);
      insert(slice, pose, n, grid, weights);
    }
    // All slices are in: divide by sampling coverage and enforce Hermitian symmetry before inversion.
    normalize(grid, weights, n);
  }

  // In-place C2R uses a physical row stride of 2*(m/2+1) floats.
  auto* real = reinterpret_cast<float*>(grid.data());
  Plan inverse([&] {
    return fftwf_plan_dft_c2r_3d(m, m, m, fft_data(grid), real, FFTW_ESTIMATE);
  });
  fftwf_execute(inverse.handle);
  // Trilinear gridding attenuates density by a sinc-squared factor along each axis.
  // Tabulate it once; the crop below divides out the product of the three factors.
  std::vector<float> response(n);
  for (int i = 0; i < n; ++i) {
    const double t = std::numbers::pi * (i - n / 2) / m;
    const double sinc = t == 0 ? 1 : std::sin(t) / t;
    response[i] = static_cast<float>(sinc * sinc);
  }
  Volume out{size, std::vector<float>(size * size * size)};
  // FFTW leaves the inverse transform unscaled, so divide by the padded voxel count m³.
  const float scale = 1.0f / float(plane * m);
  // Extract the central n³ voxels, placing the origin back at output index n/2 on each axis.
  for (int z = 0; z < n; ++z) {
    for (int y = 0; y < n; ++y) {
      const size_t row =
          (size_t(wrap(z - n / 2, m)) * m + wrap(y - n / 2, m)) * (m + 2);
      for (int x = 0; x < n; ++x) {
        const size_t i = (size_t(z) * n + y) * n + x;
        out.voxels[i] = real[row + wrap(x - n / 2, m)] * scale /
                        (response[x] * response[y] * response[z]);
      }
    }
  }
  return out;
}
}  // namespace cryomd::detail
