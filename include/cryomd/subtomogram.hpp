/// @file
/// @brief Align and average existing three-dimensional particle volumes.

#pragma once

#include <Eigen/Core>
#include <cryomd/reconstruction.hpp>

namespace cryomd {

/// Centered output-to-input sampling geometry, in array axis order.
/// For example, with identity rotation and shift (0, 0, 2), output slice z samples input slice z + 2.
struct Subtomogram {
  std::filesystem::path volumePath;  ///< Cubic MRC or SPIDER volume.
  Eigen::Matrix3d
      referenceToParticle;      ///< Proper rotation acting on column vectors.
  Eigen::Vector3d shiftVoxels;  ///< Add after rotation, in input voxels.
};

/// Map a centered output voxel x to the position sampled in the input volume.
/// R is the rotation from the Xmipp rot, tilt and psi angles; s contains the
/// shiftX, shiftY and shiftZ metadata values in voxels.
enum class TransformDirection {
  forward,  ///< Sample at R x + s: rotate the output coordinate, then add the
            ///< shift.
  inverse  ///< Sample at R x − s: rotate the output coordinate, then subtract
           ///< the shift.
};

/// @brief Average samples at referenceToParticle*x + shiftVoxels with equal
/// contributions.
/// @param particles Posed cubic volumes, all of the same size and sampling.
/// @param backend Required execution backend.
/// @param pixelSizeAngstrom Positive, finite isotropic spacing for the result.
/// @param indices Optional zero-based selection; repeated entries contribute
/// repeatedly.
/// @return Owned cubic map centered at index floor(N/2).

Volume average_subtomograms(std::span<const Subtomogram> particles,
                            Backend backend, double pixelSizeAngstrom,
                            Subset indices = {});

/// @copydoc average_subtomograms(std::span<const Subtomogram>, Backend, double, Subset)
/// @param threadsPerBlock Threads per block for configurable CUDA kernels.
///   Zero selects the default (128). Positive values must fit the active device's
///   block size limit. The CPU backend requires zero.
Volume average_subtomograms(std::span<const Subtomogram> particles,
                            Backend backend, double pixelSizeAngstrom,
                            Subset indices, int threadsPerBlock);

/// @brief Average selected XMD rows, resolving image paths relative to
/// metadata.
/// @param metadata Particle loop containing standalone volume paths and Xmipp
/// Euler angles.
/// @param backend Required execution backend.
/// @param direction Mapping from centered output coordinates to input samples;
/// see TransformDirection.
/// @param pixelSizeAngstrom Positive, finite isotropic spacing for the result.
/// @param indices Optional zero-based selection in metadata row order.
/// @return Owned cubic map centered at index floor(N/2).
Volume average_subtomograms(const std::filesystem::path& metadata,
                            Backend backend, TransformDirection direction,
                            double pixelSizeAngstrom, Subset indices = {});

/// @copydoc average_subtomograms(const std::filesystem::path&, Backend, TransformDirection, double, Subset)
/// @param threadsPerBlock Threads per block for configurable CUDA kernels.
///   Zero selects the default (128). Positive values must fit the active device's
///   block size limit. The CPU backend requires zero.
Volume average_subtomograms(const std::filesystem::path& metadata,
                            Backend backend, TransformDirection direction,
                            double pixelSizeAngstrom, Subset indices, int threadsPerBlock);
}  // namespace cryomd
