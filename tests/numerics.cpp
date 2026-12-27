/** @file
 *  @brief End-to-end reconstruction tests using analytic projections of an asymmetric phantom.
 */
#include "fixtures.hpp"
#include <cryomd/projection.hpp>
#include <iostream>
#include <limits>
#include <string_view>
#ifdef CRYOMD_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
/// Isotropic Gaussian with a center and standard deviation in pixels and a peak density.
struct Blob {
    double x;      ///< Center along world x in voxels.
    double y;      ///< Center along world y in voxels.
    double z;      ///< Center along world z in voxels.
    double sigma;  ///< Isotropic standard deviation in voxels.
    double height; ///< Density at the center of this Gaussian.
};
/// Distinct centers, heights, and widths distinguish the axes and their signs.
constexpr std::array phantom{
    Blob{-4.5, 2.3,-1.7, 1.65, 1.0}, Blob{2.8,-3.6,3.8, 1.35, 0.9},
    Blob{3.5, 3.1,-3.2, 1.5, 0.68}, Blob{-2.1,-1.8,-4.5, 1.1, 0.8}
};

/// Evaluate the analytic three-dimensional phantom at a centered voxel coordinate.
double density(double x, double y, double z) {
    double rho = 0;
    for (auto b : phantom) {
        double u=x-b.x, v=y-b.y, w=z-b.z;
        rho += b.height*std::exp(-(u*u+v*v+w*w)/(2*b.sigma*b.sigma));
    }
    return rho;
}

/// Append one square detector image by integrating each Gaussian along the viewing direction.
void project(std::vector<float>& images, int n, const cryomd::Isometry& m) {
    // Continuous analytic line integrals of translated isotropic Gaussians.
    // No FFT, interpolation, or gridding is used to construct these particles.
    std::size_t offset = images.size();
    images.resize(offset+n*n);
    for (auto b : phantom) {
        double x0 = n/2 + m[0]*b.x + m[1]*b.y + m[2]*b.z + m[3];
        double y0 = n/2 + m[4]*b.x + m[5]*b.y + m[6]*b.z + m[7];
        double amplitude = b.height*b.sigma*std::sqrt(2*std::numbers::pi);
        for (int y=0; y<n; ++y) for (int x=0; x<n; ++x) {
            double u=x-x0, v=y-y0;
            images[offset+y*n+x] += float(amplitude*std::exp(-(u*u+v*v)/(2*b.sigma*b.sigma)));
        }
    }
}

/// Compare the reconstructed density to the centered phantom using relative L2 error.
void accurate(const cryomd::Volume& volume, int n) {
    fixture::check(volume.size == std::size_t(n) && volume.voxels.size()==std::size_t(n*n*n), "volume shape");
    double power=0, error=0;
    for (int z=0; z<n; ++z) for (int y=0; y<n; ++y) for (int x=0; x<n; ++x) {
        double expected=density(x-n/2,y-n/2,z-n/2);
        double diff=volume.voxels[(z*n+y)*n+x]-expected;
        power += expected*expected;
        error += diff*diff;
    }
    double rms=std::sqrt(error/power);
    std::cout << n << "^3 phantom relative L2 error = " << rms << '\n';
    fixture::check(rms<0.24, "relative volume L2 error "+std::to_string(rms)+" (expected < 0.24)");
}

/// Compare volumes from equivalent particle inputs within floating-point tolerance.
void equivalent(const cryomd::Volume& first, const cryomd::Volume& second) {
    fixture::check(first.size == second.size && first.voxels.size() == second.voxels.size(), "volume shape mismatch");
    double error=0, power=0;
    for (std::size_t i=0; i<first.voxels.size(); ++i) {
        double d=double(first.voxels[i])-second.voxels[i];
        error += d*d;
        power += double(first.voxels[i])*first.voxels[i];
    }
    fixture::check(std::sqrt(error/power)<2e-4, "input paths or subset results disagree");
}

/// Verify physical voxel spacing independently from the MRC grid and cell dimensions.
void check_spacing(const fixture::fs::path& path, double expected) {
    std::ifstream input(path, std::ios::binary);
    input.seekg(28);
    std::array<std::int32_t, 3> samples{};
    std::array<float, 3> cell{};
    input.read(reinterpret_cast<char*>(samples.data()), sizeof(samples));
    input.read(reinterpret_cast<char*>(cell.data()), sizeof(cell));
    fixture::check(input.good(), "reading MRC sampling header");
    for (std::size_t axis = 0; axis < 3; ++axis) {
        fixture::check(samples[axis] > 0 && std::abs(cell[axis] / samples[axis] - expected) < 1e-6,
                       "incorrect exported voxel spacing");
    }
}

/// Test reconstruction, subset selection, and invariance to beam-axis translation at side n.
void run(int n, const fixture::Directory& dir, cryomd::Backend backend) {
    using namespace fixture;
    auto stackfile=dir.path/"projections.mrcs", xmd=dir.path/"projections.xmd";
    std::ofstream out(xmd);
    xmd_header(out);
    constexpr int count=193;
    std::vector<Isometry> poses;
    std::vector<float> images;
    for (int i=0; i<count; ++i) {
        Angles a{std::fmod(137.507764*i,360.), std::acos(1.-2.*(i+.5)/count)*180/std::numbers::pi,
                 std::fmod(57.31*i,360.)};
        double dx=2.3*std::cos(.83*i), dy=2.8*std::sin(.55*i);
        poses.push_back(matrix(a, dx, dy, 0));
        project(images,n,poses.back());
        out << i+1 << '@' << stackfile.string() << ' ' << a.rot << ' ' << a.tilt << ' ' << a.psi
            << ' ' << -dx << ' ' << -dy << '\n';
    }
    out.close();
    stack(stackfile,n,count,images);
    accurate(cryomd::reconstruct(stackfile, poses, backend), n);

    std::array<std::size_t,5> subset{181,7,93,0,45};
    const int threads = backend == cryomd::Backend::cuda ? 64 : 0;
    auto selected = cryomd::reconstruct(xmd, backend, subset, threads);
    auto matrix_selected = cryomd::reconstruct(stackfile, poses, backend, subset, 0);
    equivalent(selected,matrix_selected);
    std::vector<Isometry> compact_poses;
    std::vector<float> compact_images;
    for (auto i:subset) {
        compact_poses.push_back(poses[i]);
        compact_poses.back()[11] = 18.5*i+2;
        compact_images.insert(compact_images.end(), images.begin()+i*n*n, images.begin()+(i+1)*n*n);
    }
    auto compact=dir.path/"compact.mrcs";
    stack(compact,n,int(subset.size()),compact_images);
    equivalent(selected,cryomd::reconstruct(compact, compact_poses, backend));

    // Interleave references to the original and compact stacks, preserving particle order.
    std::array paths{compact, stackfile};
    std::vector<cryomd::Projection> particles;
    for (std::size_t k = 0; k < subset.size(); ++k) {
        const auto i = subset[k];
        cryomd::Projection particle;
        particle.stackIndex = k % 2;
        particle.sliceIndex = particle.stackIndex == 0 ? k : i;
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                particle.modelToCamera(row,col) = poses[i][4*row+col];
        particle.shiftPixels = {poses[i][3], poses[i][7]};
        particles.push_back(particle);
    }
    constexpr double spacing = 1.375;
    auto multi = cryomd::reconstruct(particles, paths, spacing, backend, threads);
    fixture::check_block_size_errors(backend, [&](int invalid) {
        cryomd::reconstruct(particles, paths, spacing, backend, invalid);
    });
    fixture::check(multi.pixelSizeAngstrom == spacing, "incorrect in-memory voxel spacing");
    equivalent(selected, multi);
    const auto exported = dir.path / "physical-volume.mrc";
    cryomd::write_mrc(exported, multi);
    check_spacing(exported, spacing);

    auto rejects = [&](cryomd::Projection particle, double pixel_size, const char* message) {
        try {
            cryomd::reconstruct(std::span(&particle, 1), paths, pixel_size, backend);
        } catch (const std::invalid_argument&) {
            return;
        } catch (const std::out_of_range&) {
            return;
        }
        throw std::runtime_error(message);
    };
    auto invalid = particles.front();
    invalid.stackIndex = paths.size();
    rejects(invalid, spacing, "accepted invalid stack index");
    invalid = particles.front();
    invalid.sliceIndex = compact_poses.size();
    rejects(invalid, spacing, "accepted invalid slice index");
    invalid = particles.front();
    invalid.modelToCamera.row(1) *= -1.;
    rejects(invalid, spacing, "accepted improper camera rotation");
    invalid = particles.front();
    invalid.shiftPixels.x() = std::numeric_limits<double>::quiet_NaN();
    rejects(invalid, spacing, "accepted nonfinite image displacement");
    rejects(particles.front(), 0., "accepted zero pixel size");
    rejects(particles.front(), std::numeric_limits<double>::infinity(), "accepted infinite pixel size");
}
}

/// Run phantom tests on the named backend, or verify rejection with all CUDA devices hidden.
int main(int argc, char** argv) try {
    fixture::check(argc == 2, "expected cpu, cuda, or cuda-unavailable");
    const std::string_view mode = argv[1];
    fixture::Directory dir;
    if (mode == "cuda-unavailable") {
        const auto path = dir.path / "one.mrcs";
        fixture::stack(path, 4, 1, std::vector<float>(16, 1.0f));
        std::array<cryomd::Isometry, 1> poses{fixture::matrix({}, 0, 0, 0)};
        try {
            cryomd::reconstruct(path, poses, cryomd::Backend::cuda);
        } catch (const std::runtime_error& error) {
            fixture::check(std::string_view(error.what()).find("CUDA") != std::string_view::npos,
                           "expected an explicit CUDA error");
            return 0;
        }
        throw std::runtime_error("CUDA reconstruction succeeded with all devices hidden");
    }
    fixture::check(mode == "cpu" || mode == "cuda", "unrecognized numerical test mode");
#ifdef CRYOMD_TEST_CUDA
    if (mode == "cuda") {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && count == 0)) {
            std::cerr << "Skipping CUDA numerics: no CUDA device or compatible driver\n";
            return 77;
        }
        fixture::check(status == cudaSuccess, cudaGetErrorString(status));
    }
#endif
    const auto backend = mode == "cpu" ? cryomd::Backend::cpu : cryomd::Backend::cuda;
    run(32, dir, backend);
    run(31, dir, backend);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
