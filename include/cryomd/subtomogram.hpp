/// @file
/// @brief Align and average existing three-dimensional particle volumes.
#pragma once
#include <cryomd/reconstruction.hpp>
#include <Eigen/Core>

namespace cryomd {
/// Centered output-to-input sampling geometry, in array axis order.
struct Subtomogram {
    std::filesystem::path volumePath; ///< Cubic MRC or SPIDER volume.
    Eigen::Matrix3d referenceToParticle; ///< Proper rotation acting on column vectors.
    Eigen::Vector3d shiftVoxels; ///< Add after rotation, in input voxels.
};
/// Select the mdspace/Xmipp metadata transformation convention.
enum class TransformDirection {
    forward, ///< Apply the forward mdspace geometry command.
    inverse  ///< Negate all shifts and apply the inverse mdspace geometry command.
};
/// @brief Average samples at referenceToParticle*x + shiftVoxels with equal contributions.
/// @param particles Posed cubic volumes, all of the same size and sampling.
/// @param backend Required execution backend.
/// @param pixelSizeAngstrom Positive, finite isotropic spacing for the result.
/// @param indices Optional zero-based selection; repeated entries contribute repeatedly.
/// @return Owned cubic map centered at index floor(N/2).
Volume average_subtomograms(std::span<const Subtomogram> particles, Backend backend,
                            double pixelSizeAngstrom, Subset indices = {});
/// @brief Average selected XMD rows, resolving image paths relative to metadata.
/// @param metadata Particle loop containing standalone volume paths and Xmipp Euler angles.
/// @param backend Required execution backend.
/// @param direction Reproduce mdspace's forward or inverse Xmipp alignment command.
/// @param pixelSizeAngstrom Positive, finite isotropic spacing for the result.
/// @param indices Optional zero-based selection in metadata row order.
/// @return Owned cubic map centered at index floor(N/2).
Volume average_subtomograms(const std::filesystem::path& metadata, Backend backend,
                            TransformDirection direction, double pixelSizeAngstrom,
                            Subset indices = {});
}
