/// @file
/// @brief Streaming interface between file readers and Fourier reconstruction backends.
#pragma once
#include <cryomd/reconstruction.hpp>
#include <functional>

/// Internal data loading, backend dispatch, and reconstruction routines.
namespace cryomd::detail {
/// Detector basis vectors expressed in world coordinates and observed image displacement.
struct Pose {
    float row0[3]; ///< World-space direction of the column axis.
    float row1[3]; ///< World-space direction of the row axis.
    float dx;      ///< Observed column displacement in pixels.
    float dy;      ///< Observed row displacement in pixels.
};

/// Synchronous reader for a contiguous range in selection order.
/// Starting at first, fill count consecutive size×size images and their poses
/// in caller-owned buffers. Both buffers are valid for the callback duration.
using LoadBatch = std::function<void(std::size_t first, std::size_t count, float* images, Pose* poses)>;

/// @brief Dispatch to the requested backend or throw if unavailable.
/// @param size Positive number of pixels per image side.
/// @param particles Number of selected particles, including repeated selections.
/// @param load Callback reading only the requested range.
/// @return Centered cubic volume after weight normalization and gridding correction.
/// @param backend Required execution backend.
Volume reconstruct_selected(Backend backend, std::size_t size, std::size_t particles, const LoadBatch& load);

/// @brief Stream single images through an FFTW real FFT and accumulate on the CPU.
/// @return Centered cubic density map.
Volume reconstruct_cpu(std::size_t size, std::size_t particles, const LoadBatch& load);

/// @brief Transform batches using cuFFT and accumulate the half-complex grid on the GPU.
/// @return Centered cubic density map.
Volume reconstruct_gpu(std::size_t size, std::size_t particles, const LoadBatch& load);
}
