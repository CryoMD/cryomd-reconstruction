/** @file
 *  @brief Verify subtomogram sampling against independent Xmipp output volumes.
 */
#include "fixtures.hpp"
#include <cryomd/subtomogram.hpp>
#include <iostream>
#include <limits>
#include <string_view>
#ifdef CRYOMD_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
using cryomd::Backend;
using cryomd::Subtomogram;
using cryomd::TransformDirection;
namespace fs = std::filesystem;

/// Read the float32 voxel payload from the fixed, little-endian Xmipp reference maps.
cryomd::Volume reference(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::array<std::int32_t,256> header{};
    in.read(reinterpret_cast<char*>(header.data()), sizeof(header));
    const auto n = header[0];
    fixture::check(in && n > 0 && n < 128 && header[1] == n && header[2] == n &&
                   header[3] == 2 && header[23] >= 0, "invalid reference map " + path.string());
    std::vector<float> data(std::size_t(n)*n*n);
    in.seekg(1024 + header[23]);
    in.read(reinterpret_cast<char*>(data.data()), data.size()*sizeof(float));
    fixture::check(in.good(), "truncated reference map " + path.string());
    return {std::size_t(n), std::move(data)};
}

/// Compare all voxels, including wrapped corners, and report metric values for diagnostics.
void compare(const cryomd::Volume& actual, const cryomd::Volume& expected, const std::string& name) {
    fixture::check(actual.size == expected.size && actual.voxels.size() == expected.voxels.size(),
                   name + " dimensions");
    double peak = 0, error = 0, power = 0, worst = 0;
    for (std::size_t k = 0; k < expected.voxels.size(); ++k) {
        const double value = expected.voxels[k];
        double d = actual.voxels[k] - value;
        worst = std::max(worst, std::abs(d));
        peak = std::max(peak, std::abs(value));
        error += d*d;
        power += value*value;
    }
    const double rms = std::sqrt(error / power), maximum = worst / peak;
    std::cout << name << " relative L2 " << rms << ", maximum error / peak " << maximum << '\n';
    fixture::check(rms < 2e-5 && maximum < 1e-4, name + " disagrees with reference");
}

/// Derive the pull-sampling matrix from a spherical detector basis independently of the library.
Subtomogram particle(const fs::path& path, fixture::Angles angles, Eigen::Vector3d shift,
                     TransformDirection direction) {
    const auto camera = fixture::matrix(angles, 0, 0, 0);
    Eigen::Matrix3d e;
    for (int i=0; i<3; ++i) for (int j=0; j<3; ++j) e(i,j) = camera[4*i+j];
    if (direction == TransformDirection::inverse) return {path,e,-shift};
    return {path,e,shift};
}

/// Check full-volume parity of both public input paths, and sparse and repeated row selection.
void verify(const fs::path& dir, Backend backend) {
    constexpr double spacing = 1.625;
    const auto metadata = dir/"particles.xmd";
    const int threads = backend == Backend::cuda ? 64 : 0;
    for (auto direction : {TransformDirection::forward, TransformDirection::inverse}) {
        const std::string label = direction == TransformDirection::forward ? "forward" : "inverse";
        const auto expected = reference(dir/(label+".mrc"));
        auto xmd = cryomd::average_subtomograms(metadata, backend, direction, spacing, {}, 0);
        fixture::check(xmd.pixelSizeAngstrom == spacing, "averaged map voxel size");
        compare(xmd, expected, dir.filename().string() + " " + label + " XMD");

        std::array particles{
            particle(dir/"first.mrc", {31,52,-17}, {0.75,-1.125,1.5}, direction),
            particle(dir/"second.vol", {-23,77,19}, {-1,0.375,-0.5}, direction)};
        auto direct = cryomd::average_subtomograms(particles, backend, spacing, {}, threads);
        compare(direct, expected, dir.filename().string() + " " + label + " matrix");

        std::array<std::size_t,3> rows{1,0,1};
        std::array compact{particles[1], particles[0], particles[1]};
        auto selected = cryomd::average_subtomograms(metadata, backend, direction, spacing, rows);
        auto replicated = cryomd::average_subtomograms(compact, backend, spacing);
        compare(selected, replicated, "repeated selection");
    }
}

/// Check pure identity, input validation, and skipping an unselected missing volume.
void identity_and_errors(const fs::path& dir, Backend backend) {
    const auto path = dir/"first.mrc";
    const Subtomogram first{path,Eigen::Matrix3d::Identity(),Eigen::Vector3d::Zero()};
    std::array particles{first, first};
    particles[1].volumePath = dir/"missing.vol";
    std::array<std::size_t,1> first_row{0};
    compare(cryomd::average_subtomograms(particles, backend, 1, first_row), reference(path), "identity");
    auto shifted = reference(path);
    const auto plane = shifted.size * shifted.size;
    std::rotate(shifted.voxels.begin(), shifted.voxels.begin() + 2*plane, shifted.voxels.end());
    particles[0].shiftVoxels.z() = 2;
    compare(cryomd::average_subtomograms(particles, backend, 1, first_row), shifted, "wrapped +2 z shift");
    particles[0] = first;
    auto rejects = [](auto&& call, const char* message) {
        try { call(); }
        catch (const std::exception&) { return; }
        throw std::runtime_error(message);
    };
    rejects([&]{ cryomd::average_subtomograms(particles, backend, 1); }, "accepted missing volume");
    first_row[0] = 2;
    rejects([&]{ cryomd::average_subtomograms(particles, backend, 1, first_row); }, "accepted bad index");
    auto one = std::span(particles).first(1);
    fixture::check_block_size_errors(backend, [&](int invalid) {
        cryomd::average_subtomograms(one, backend, 1, {}, invalid);
    });
    rejects([&]{ cryomd::average_subtomograms(one, backend, 0); }, "accepted zero pixel size");
    particles[0].referenceToParticle(2,2) = -1;
    rejects([&]{ cryomd::average_subtomograms(one, backend, 1); }, "accepted improper transform");
    particles[0] = first;
    particles[0].shiftVoxels.z() = std::numeric_limits<double>::quiet_NaN();
    rejects([&]{ cryomd::average_subtomograms(one, backend, 1); }, "accepted nonfinite shift");
}
}

/// Run the odd- and even-sided cases on the backend chosen by CTest.
int main(int argc, char** argv) try {
    fixture::check(argc == 3, "expected backend and fixture directory");
    const auto mode = std::string_view(argv[1]);
    fixture::check(mode == "cpu" || mode == "cuda", "invalid backend");
#ifdef CRYOMD_TEST_CUDA
    if (mode == "cuda") {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && count == 0)) {
            std::cerr << "Skipping averaging parity: no CUDA device or compatible driver\n";
            return 77;
        }
        fixture::check(status == cudaSuccess, cudaGetErrorString(status));
    }
#endif
    const auto backend = mode == "cpu" ? Backend::cpu : Backend::cuda;
    const fs::path root(argv[2]);
    verify(root/"7", backend);
    verify(root/"8", backend);
    identity_and_errors(root/"7", backend);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
