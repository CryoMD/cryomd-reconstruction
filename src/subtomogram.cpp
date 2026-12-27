/// @file
/// @brief Selected-volume loading and centered inverse sampling for subtomogram averaging.
#include <cryomd/subtomogram.hpp>
#include "average_cpu.hpp"
#include "average_cuda.hpp"
#include "io.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cryomd {
namespace {
using detail::io::Particle;

/// Validate selected volumes and hand one cube at a time to the requested backend.
Volume average_selected(std::span<const Particle> particles, Backend backend, double spacing, int threadsPerBlock) {
    if (backend == Backend::cpu && threadsPerBlock != 0)
        throw std::invalid_argument("The CPU backend requires threadsPerBlock to be zero");
    if (!std::isfinite(spacing) || spacing <= 0)
        throw std::invalid_argument("Pixel size must be finite and positive");
    // Check the selected headers first so a mismatched cube is caught before averaging begins.
    std::vector<detail::io::Stack> layouts;
    layouts.reserve(particles.size());
    for (const auto& p : particles) {
        detail::io::validate_matrix(p.matrix);
        auto layout = detail::io::inspect_volume(p.path);
        if (!layouts.empty() && layout.side != layouts.front().side)
            throw std::invalid_argument("Subtomograms must have matching dimensions");
        layouts.push_back(layout);
    }
    const auto n = layouts.front().side;
    auto load = [&](std::size_t i, float* dst, double* transform) {
        detail::io::read_volume(particles[i].path, layouts[i], dst);
        // The sampler only needs the top three rows of the homogeneous transform.
        std::copy_n(particles[i].matrix.begin(), 12, transform);
    };
    Volume result;
    switch (backend) {
    case Backend::cpu:
        result = detail::average_cpu(n, particles.size(), load);
        break;
    case Backend::cuda:
#ifdef CRYOMD_HAS_CUDA
        result = detail::average_cuda(n, particles.size(), load, threadsPerBlock);
        break;
#else
        throw std::runtime_error("CUDA backend unavailable: this library was built without CUDA support");
#endif
    default:
        throw std::invalid_argument("Unknown averaging backend");
    }
    result.pixelSizeAngstrom = spacing;
    return result;
}
}

Volume average_subtomograms(std::span<const Subtomogram> particles, Backend backend,
                            double pixelSizeAngstrom, Subset indices) {
    return average_subtomograms(particles, backend, pixelSizeAngstrom, indices, 0);
}

Volume average_subtomograms(std::span<const Subtomogram> particles, Backend backend,
                            double pixelSizeAngstrom, Subset indices, int threadsPerBlock) {
    detail::io::check_selection(indices, particles.size());
    std::vector<Particle> selected;
    const auto count = indices ? indices->size() : particles.size();
    selected.reserve(count);
    // Keep selection order and duplicates: each entry contributes once to the mean.
    for (std::size_t j = 0; j < count; ++j) {
        const auto& p = particles[indices ? (*indices)[j] : j];
        // Copy by row and column so the packed transform is independent of Eigen storage order.
        Isometry m{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) m[4*r+c] = p.referenceToParticle(r,c);
            m[4*r+3] = p.shiftVoxels[r];
        }
        m[15] = 1;
        selected.push_back({p.volumePath, 0, m, true});
    }
    return average_selected(selected, backend, pixelSizeAngstrom, threadsPerBlock);
}

Volume average_subtomograms(const std::filesystem::path& metadata, Backend backend,
                            TransformDirection direction, double pixelSizeAngstrom, Subset indices) {
    return average_subtomograms(metadata, backend, direction, pixelSizeAngstrom, indices, 0);
}

Volume average_subtomograms(const std::filesystem::path& metadata, Backend backend,
                            TransformDirection direction, double pixelSizeAngstrom, Subset indices, int threadsPerBlock) {
    if (direction != TransformDirection::forward && direction != TransformDirection::inverse)
        throw std::invalid_argument("Unknown subtomogram transform direction");
    // Enable volume geometry so the metadata reader keeps the Z shift as well as X and Y.
    auto particles = detail::io::read_xmd(metadata, indices, true);
    for (auto& p : particles) {
        if (!p.standalone) throw std::invalid_argument("Subtomograms require standalone volume references");
        // The metadata loader stores [R|-s]. Forward uses the stored shift's original sign.
        if (direction == TransformDirection::forward) {
            for (int r = 0; r < 3; ++r) p.matrix[4*r+3] *= -1;
        }
    }
    return average_selected(particles, backend, pixelSizeAngstrom, threadsPerBlock);
}
}
