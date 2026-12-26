/// @file
/// @brief Shared cubic spline kernels for Xmipp-compatible subtomogram resampling.
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef __CUDACC__
#define CRYOMD_SPLINE_HD __host__ __device__
#else
#define CRYOMD_SPLINE_HD
#endif

namespace cryomd::detail::spline {

/// Inverse map from centered output coordinates to centered input coordinates.
struct Transform {
    double row[3][4]; ///< Three affine rows in x, y, z order.
};

/// Validate cube extents before allocating storage or computing voxel indices.
inline std::size_t voxel_count(std::size_t n, std::size_t count) {
    constexpr auto capacity = std::numeric_limits<std::size_t>::max() / sizeof(double);
    if (!n || !count) throw std::invalid_argument("averaging requires nonempty input");
    if (n > capacity/n/n) throw std::length_error("subtomogram too large");
    return n*n*n;
}

/// Reduce translations modulo the box width before adding local coordinates.
inline Transform periodic_transform(const double* matrix, int n) {
    Transform transform{};
    for (int d = 0; d < 3; ++d) {
        for (int j = 0; j < 3; ++j) transform.row[d][j] = matrix[4*d+j];
        transform.row[d][3] = std::remainder(matrix[4*d+3], double(n));
    }
    return transform;
}

/// Test whether every output sample is already at its input position.
inline bool identity(const Transform& t) {
    for (int d = 0; d < 3; ++d)
        for (int j = 0; j < 4; ++j)
            if (t.row[d][j] != double(d == j)) return false;
    return true;
}

/// Precompute inverse pivots for the cubic cardinal-to-basic coefficient solve.
/// Mirroring around pixel edges gives endpoint diagonals of 5 and interior diagonals of 4.
inline std::vector<double> pivots(int n) {
    std::vector<double> inverse(n);
    inverse[0] = 0.2;
    for (int i = 1; i < n; ++i)
        inverse[i] = 1.0 / ((i == n-1 ? 5.0 : 4.0) - inverse[i-1]);
    return inverse;
}

/// Solve c[i-1]+4*c[i]+c[i+1]=6*f[i] on one mirrored, strided line in place.
CRYOMD_SPLINE_HD inline void filter_line(double* coeff, const double* inverse, int n,
                                         std::size_t stride, std::size_t line) {
    if (n == 1) return;
    double* p = coeff + line%stride + (line/stride)*stride*n;
    p[0] *= 6.0*inverse[0];
    for (int i = 1; i < n; ++i) {
        const auto j = i*stride;
        p[j] = (6.0*p[j] - p[j-stride])*inverse[i];
    }
    for (int i = n-2; i >= 0; --i) {
        const auto j = i*stride;
        p[j] -= inverse[i]*p[j+stride];
    }
}

/// Four cubic B-spline weights and their reflected coefficient indices.
struct Taps {
    int index[4]; ///< Input array indices after reflection across the box faces.
    double weight[4]; ///< Cubic basis values at these indices.
};

/// Wrap a continuous coordinate into the box, then mirror its cubic interpolation stencil.
CRYOMD_SPLINE_HD inline Taps taps(double q, int n) {
    q -= ::floor((q+0.5)/n)*n;
    const int base = static_cast<int>(::floor(q));
    const double t = q-base, s = 1.0-t;
    Taps a{};
    a.weight[0] = s*s*s/6.0;
    a.weight[1] = (4.0 - 6.0*t*t + 3.0*t*t*t)/6.0;
    a.weight[2] = (4.0 - 6.0*s*s + 3.0*s*s*s)/6.0;
    a.weight[3] = t*t*t/6.0;
    for (int k = 0; k < 4; ++k) {
        int i = base+k-1;
        if (i < 0) i = -1-i;
        if (i >= n) i = 2*n-1-i;
        a.index[k] = n == 1 ? 0 : i;
    }
    return a;
}

/// Sample the transformed volume at output voxel i using a separable cubic B-spline.
CRYOMD_SPLINE_HD inline double sample(const double* coeff, Transform t, int n, std::size_t i) {
    const int x = int(i % n)-n/2;
    const int y = int((i/n) % n)-n/2;
    const int z = int(i/(std::size_t(n)*n))-n/2;
    Taps a[3];
    for (int d = 0; d < 3; ++d) {
        const auto* r = t.row[d];
        a[d] = taps(r[0]*x + r[1]*y + r[2]*z + r[3] + n/2, n);
    }
    double sum = 0;
    for (int k = 0; k < 4; ++k) {
        double plane = 0;
        for (int j = 0; j < 4; ++j) {
            const auto row = (std::size_t(a[2].index[k])*n+a[1].index[j])*n;
            double line = 0;
            for (int h = 0; h < 4; ++h) line += a[0].weight[h]*coeff[row+a[0].index[h]];
            plane += a[1].weight[j]*line;
        }
        sum += a[2].weight[k]*plane;
    }
    return sum;
}
} // namespace cryomd::detail::spline
#undef CRYOMD_SPLINE_HD
