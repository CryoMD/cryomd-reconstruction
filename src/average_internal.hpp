/// @file
/// @brief Streaming contract for three-dimensional resampling.
#pragma once
#include <cryomd/reconstruction.hpp>
#include <functional>
namespace cryomd::detail {
/// Fill one n³ float volume and twelve row-major centered inverse-mapping coefficients.
using LoadSubtomogram = std::function<void(std::size_t,float*,double*)>;
/// Stream volumes into a CPU spline-resampled mean.
Volume average_cpu(std::size_t n,std::size_t count,const LoadSubtomogram& load);
/// Stream volumes into a GPU spline-resampled mean.
Volume average_cuda(std::size_t n,std::size_t count,const LoadSubtomogram& load);
}
