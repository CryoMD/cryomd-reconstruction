/// @file
/// @brief Selected-volume loading and centered inverse sampling for subtomogram averaging.
#include <cryomd/subtomogram.hpp>
#include "average_internal.hpp"
#include "io_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cryomd {
namespace {
using detail::io::Particle;

/// Validate selected volumes and hand one cube at a time to the requested backend.
Volume average_selected(std::span<const Particle> particles, Backend backend, double spacing) {
    if (!std::isfinite(spacing) || spacing <= 0)
        throw std::invalid_argument("Pixel size must be finite and positive");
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
        std::copy_n(particles[i].matrix.begin(), 12, transform);
    };
    Volume result;
    switch (backend) {
    case Backend::cpu:
        result = detail::average_cpu(n, particles.size(), load);
        break;
    case Backend::cuda:
#ifdef CRYOMD_HAS_CUDA
        result = detail::average_cuda(n, particles.size(), load);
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
    detail::io::check_selection(indices, particles.size());
    std::vector<Particle> selected;
    const auto count = indices ? indices->size() : particles.size();
    selected.reserve(count);
    for (std::size_t j = 0; j < count; ++j) {
        const auto& p = particles[indices ? (*indices)[j] : j];
        Isometry m{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) m[4*r+c] = p.referenceToParticle(r,c);
            m[4*r+3] = p.shiftVoxels[r];
        }
        m[15] = 1;
        selected.push_back({p.volumePath, 0, m, true});
    }
    return average_selected(selected, backend, pixelSizeAngstrom);
}

Volume average_subtomograms(const std::filesystem::path& metadata, Backend backend,
                            TransformDirection direction, double pixelSizeAngstrom, Subset indices) {
    if (direction != TransformDirection::forward && direction != TransformDirection::inverse)
        throw std::invalid_argument("Unknown subtomogram transform direction");
    auto particles = detail::io::read_xmd(metadata, indices, true);
    for (auto& p : particles) {
        if (!p.standalone) throw std::invalid_argument("Subtomograms require standalone volume references");
        // read_xmd supplies [R|-s]. This already samples the inverse mdspace command.
        // For the forward command, invert the applied [R|s] to sample [R^T|-R^T s].
        if (direction == TransformDirection::forward) {
            auto& m = p.matrix;
            const auto original = m;
            for (int r = 0; r < 3; ++r) {
                m[4*r+3] = 0;
                for (int c = 0; c < 3; ++c) {
                    m[4*r+c] = original[4*c+r];
                    m[4*r+3] += original[4*c+r] * original[4*c+3];
                }
            }
        }
    }
    return average_selected(particles, backend, pixelSizeAngstrom);
}
}
