/// @file
/// @brief Streaming CPU average of aligned, cubic B-spline-resampled subtomograms.
#include "average_internal.hpp"
#include "average_spline.hpp"
#include <algorithm>

namespace cryomd::detail {
Volume average_cpu(std::size_t n, std::size_t count, const LoadSubtomogram& load) {
    const auto voxels = spline::voxel_count(n,count);
    std::vector<double> sum(voxels), coeff(voxels);
    std::vector<float> input(voxels);
    const auto inverse = spline::pivots(static_cast<int>(n));
    for (std::size_t particle = 0; particle < count; ++particle) {
        double matrix[12];
        load(particle,input.data(),matrix);
        const auto t = spline::periodic_transform(matrix,n);
        if (spline::identity(t)) {
            for (std::size_t i = 0; i < voxels; ++i) sum[i] += input[i];
            continue;
        }
        std::copy(input.begin(),input.end(),coeff.begin());
        for (auto stride : {std::size_t{1},n,n*n})
            for (std::size_t line = 0; line < n*n; ++line)
                spline::filter_line(coeff.data(),inverse.data(),n,stride,line);
        for (std::size_t i = 0; i < voxels; ++i) sum[i] += spline::sample(coeff.data(),t,n,i);
    }
    for (std::size_t i = 0; i < voxels; ++i) input[i] = static_cast<float>(sum[i]/count);
    return {n,std::move(input)};
}
} // namespace cryomd::detail
