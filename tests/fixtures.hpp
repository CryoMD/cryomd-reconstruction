/** @file
 *  @brief Independent MRC, metadata, and camera geometry fixtures.
 */

#pragma once

#include <cryomd/reconstruction.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

/// Helpers shared by the host and numerical tests.
namespace fixture {

namespace fs = std::filesystem;
using cryomd::Isometry;

/// Throw a runtime error carrying the assertion message if the condition fails.
/// @param passed Assertion result.
/// @param message Diagnostic on failure.
/// @throws std::runtime_error If the assertion fails.
inline void check(bool passed, const std::string& message) {
    if (!passed) throw std::runtime_error(message);

}

/// Require invalid block sizes to be reported as caller argument errors.
template<class Operation>
void check_block_size_errors(cryomd::Backend backend, Operation operation) {
    auto rejects = [&](int threads) {
        try {
            operation(threads);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("accepted invalid threadsPerBlock " + std::to_string(threads));
    };
    rejects(-1);
    rejects(2048);
    if (backend == cryomd::Backend::cpu) rejects(64);
}

/// Own a unique temporary directory for the lifetime of one test run.
struct Directory {
    /// Absolute path to the temporary fixture directory.
    fs::path path;

    /// Create the directory with mkdtemp.
    Directory() {
        auto pattern = (fs::temp_directory_path() / "cryomd-test-XXXXXX").string();
        check(::mkdtemp(pattern.data()) != nullptr, "creating temporary fixture directory");
        path = pattern;
    }

    /// Remove generated fixtures during stack unwinding.
    ~Directory() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

/// Write count square float32 MRC sections from contiguous, x-fastest pixels.
/// @param path Destination MRC stack.
/// @param side Section side length in pixels.
/// @param count Number of sections.
/// @param pixels Packed x-fastest section data.
inline void stack(const fs::path& path, int side, int count, const std::vector<float>& pixels) {
    check(pixels.size() == std::size_t(side) * side * count, "invalid stack fixture");
    std::array<char, 1024> header{};
    auto put = [&](int pos, std::int32_t value) { std::memcpy(header.data() + pos, &value, 4); };
    put(0, side); put(4, side); put(8, count); put(12, 2);
    put(28, side); put(32, side); put(36, 1);
    put(64, 1); put(68, 2); put(72, 3);
    std::memcpy(header.data() + 208, "MAP ", 4);
    header[212] = header[213] = 0x44;
    std::ofstream out(path, std::ios::binary);
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * sizeof(float));
    check(out.good(), "writing fixture stack");

}

/// Xmipp viewing azimuth, polar tilt, and in-plane angle, in degrees.
struct Angles {
    double rot;  ///< Xmipp azimuth in degrees.
    double tilt; ///< Xmipp inclination in degrees.
    double psi;  ///< Xmipp in-plane angle in degrees.
};

/// Construct a world-to-detector rotation from the spherical tangent basis.
/// The final column stores detector translations in pixels.
/// @param angles Euler pose in degrees.
/// @param dx Detector X displacement.
/// @param dy Detector Y displacement.
/// @param dz Detector Z displacement.
/// @return Row-major homogeneous pose.
inline Isometry matrix(Angles angles, double dx, double dy, double dz) {
    // Detector basis from a viewing direction and local spherical tangent vectors.
    double r = angles.rot * std::numbers::pi / 180;
    double t = angles.tilt * std::numbers::pi / 180;
    double p = angles.psi * std::numbers::pi / 180;
    std::array tangent{std::cos(t)*std::cos(r), std::cos(t)*std::sin(r), -std::sin(t)};
    std::array azimuth{-std::sin(r), std::cos(r), 0.};
    Isometry m{0,0,0,dx, 0,0,0,dy, std::sin(t)*std::cos(r),std::sin(t)*std::sin(r),std::cos(t),dz, 0,0,0,1};
    for (int j = 0; j < 3; ++j) {
        m[j] = std::cos(p)*tangent[j] + std::sin(p)*azimuth[j];
        m[4+j] = -std::sin(p)*tangent[j] + std::cos(p)*azimuth[j];
    }
    return m;

}

/// Start a particle loop with image, rot/tilt/psi, and X/Y alignment shifts.
/// @param[out] out Stream receiving the STAR loop header.
inline void xmd_header(std::ostream& out) {
    out << "# XMIPP_STAR_1 *\ndata_particles\nloop_\n_image\n_angleRot\n_angleTilt\n_anglePsi\n_shiftX\n_shiftY\n"
        << std::setprecision(16);

}
}
