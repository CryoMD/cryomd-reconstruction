/// @file
/// @brief Public entry points for density reconstruction and MRC export.

#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

/// Reconstruction of centered particle images with known world-to-detector poses.
namespace cryomd {

/// Execution backend required for a reconstruction call.
enum class Backend {
  cpu,  ///< Single-precision FFTW on the host.
  cuda  ///< cuFFT and CUDA kernels on the GPU.
};

/// @brief Exercise CUDA Fourier reconstruction and subtomogram averaging on tiny in-memory inputs.
/// @return True on success, false for a CPU-only build or absent CUDA device.
/// @throws std::runtime_error If CUDA initialization or either operation fails.
bool cuda_available();

/// Row-major 4×4 homogeneous transform acting on centered column vectors.
/// Its rotation must be right-handed and orthonormal. The first three entries
/// of the last column are the X, Y, and Z translations, respectively.
using Isometry = std::array<double, 16>;

/// Optional zero-based particle indices. An absent value selects all particles.
/// A supplied span must be nonempty and valid for the duration of the call.
/// Entries are used in order, and duplicates give repeated contributions.
using Subset = std::optional<std::span<const std::size_t>>;

/// An owning, cubic density map with the coordinate origin at index floor(size/2).
struct Volume {
  std::size_t size;                ///< Number of voxels along each axis.
  std::vector<float> voxels;       ///< Contiguous values indexed by (z*size + y)*size + x.
  double pixelSizeAngstrom = 1.0;  ///< Isotropic spacing in angstroms per voxel.
};

/// @brief Reconstruct particles from the first Xmipp STAR loop containing an image column.
/// @param metadata XMD file. Relative image paths resolve from its directory.
///   Stack references use one-based section numbers. Angles are in degrees and
///   missing X/Y alignment shifts default to zero pixels.
/// @param backend Required execution backend. Unavailability raises an exception.
/// @param indices Optional selection of zero-based metadata rows.
/// @return Owned density map with the same side length as each selected image.
/// @throws std::invalid_argument For unsupported geometry, malformed metadata, or empty selection.
/// @throws std::out_of_range For invalid particle indices or stack references.
/// @throws std::runtime_error For file or reconstruction backend errors.
/// @see Isometry, Subset
Volume reconstruct(const std::filesystem::path& metadata, Backend backend, Subset indices = {});

/// @copydoc reconstruct(const std::filesystem::path&, Backend, Subset)
/// @param threadsPerBlock Threads per block for configurable CUDA kernels.
///   Zero selects the default (256). Positive values must fit the active device's
///   block size limit. The CPU backend requires zero.
Volume reconstruct(const std::filesystem::path& metadata, Backend backend, Subset indices,
                   int threadsPerBlock);

/// @brief Reconstruct directly from world-to-detector matrices and an image stack.
/// @param stack Square MRC/MRCS image stack or real-space float32 SPIDER (.stk) stack.
/// @param poses One rigid transform per stack section, including unselected sections.
///   X and Y translations are observed displacements in pixels. Translation
///   along detector Z has no effect on a 2D projection.
/// @param backend Required execution backend. Unavailability raises an exception.
/// @param indices Optional selection of zero-based sections.
/// @return Owned density map in the world frame, with x varying fastest.
/// @throws std::invalid_argument For mismatched pose counts, invalid selected transforms, or empty selection.
/// @throws std::out_of_range For indices outside the stack.
/// @throws std::runtime_error For file or reconstruction backend errors.
Volume reconstruct(const std::filesystem::path& stack, std::span<const Isometry> poses,
                   Backend backend, Subset indices = {});

/// @copydoc reconstruct(const std::filesystem::path&, std::span<const Isometry>, Backend, Subset)
/// @param threadsPerBlock Threads per block for configurable CUDA kernels.
///   Zero selects the default (256). Positive values must fit the active device's
///   block size limit. The CPU backend requires zero.
Volume reconstruct(const std::filesystem::path& stack, std::span<const Isometry> poses,
                   Backend backend, Subset indices, int threadsPerBlock);

/// @brief Write a cubic map in MRC mode 2 (float32) with the volume's isotropic voxel spacing.
/// @param path Destination file, created or overwritten.
/// @param volume Nonempty cubic map with finite voxel values.
/// @throws std::invalid_argument For invalid dimensions, voxel count, or nonfinite values.
/// @throws std::runtime_error If writing the output fails.
void write_mrc(const std::filesystem::path& path, const Volume& volume);

}  // namespace cryomd
