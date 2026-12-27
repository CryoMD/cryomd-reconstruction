/// @file
/// @brief CPU projection reconstruction.

#pragma once

#include "projection_batch.hpp"

namespace cryomd::detail {

/// @brief Stream single images through an FFTW real FFT and accumulate on the CPU.
/// @param size Positive side length of each square detector image, in pixels.
/// @param particles Positive number of images in selection order.
/// @param load Supplies pixels and poses for each requested batch.
/// @throws std::length_error If the image exceeds the supported transform dimensions.
/// @return Centered cubic density map.
Volume reconstruct_cpu(std::size_t size, std::size_t particles, const LoadBatch& load);

}  // namespace cryomd::detail
