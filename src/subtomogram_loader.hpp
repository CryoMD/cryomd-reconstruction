/// @file
/// @brief Streaming contract for three-dimensional resampling.

#pragma once

#include <cryomd/reconstruction.hpp>
#include <functional>

namespace cryomd::detail {

// Both backends request one cube at a time and reuse their buffers for the next particle.
/// Fill one n³ float volume and twelve row-major centered inverse-mapping coefficients.
/// Arguments are the zero-based selected volume index, a writable x-fastest sample
/// array, and a writable 3×4 output-to-input matrix. Both arrays are caller-owned
/// and valid only during the synchronous call.
using LoadSubtomogram = std::function<void(std::size_t, float*, double*)>;

}  // namespace cryomd::detail
