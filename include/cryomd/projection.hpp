/// @file
/// @brief Eigen-based interface for combining particle images from multiple stacks.

#pragma once

#include <cryomd/reconstruction.hpp>
#include <Eigen/Core>

namespace cryomd {

/// One image and its pose in a common world coordinate frame.
struct Projection {
  std::size_t stackIndex;         ///< Zero-based index into the supplied paths.
  std::size_t sliceIndex;         ///< Zero-based image section within that stack.
  Eigen::Matrix3d modelToCamera;  ///< Proper rotation acting on centered column vectors.
  Eigen::Vector2d shiftPixels;    ///< Observed image displacement along columns and rows.
};

/// @brief Reconstruct one volume from the listed images, each contributing equally.
/// @param particles Selected slices and poses in processing order. Repetitions are permitted.
/// @param stacks MRC/MRCS or float32 SPIDER stack paths. Referenced slices must have matching square dimensions.
/// @param pixelSizeAngstrom Common sampling interval of the input images in angstroms.
/// @param backend Required execution backend.
/// @return Centered cubic map with the supplied isotropic voxel spacing.
/// @throws std::out_of_range For invalid stack or slice indices.
/// @throws std::invalid_argument For invalid geometry, dimensions, spacing or empty input.
/// @throws std::runtime_error For file or reconstruction backend errors.
Volume reconstruct(std::span<const Projection> particles,
                   std::span<const std::filesystem::path> stacks, double pixelSizeAngstrom,
                   Backend backend);

/// @copydoc reconstruct(std::span<const Projection>, std::span<const std::filesystem::path>, double, Backend)
/// @param threadsPerBlock Threads per block for configurable CUDA kernels.
///   Zero selects the default (256). Positive values must fit the active device's
///   block size limit. The CPU backend requires zero.
Volume reconstruct(std::span<const Projection> particles,
                   std::span<const std::filesystem::path> stacks, double pixelSizeAngstrom,
                   Backend backend, int threadsPerBlock);

}  // namespace cryomd
