/// @file
/// @brief Shared volume, image-reference and Xmipp metadata input routines.
#pragma once
#include <cryomd/reconstruction.hpp>
#include <cstdint>

namespace cryomd::detail::io {
/// Layout and file bounds used to locate and validate individual image sections.
struct Stack {
    std::size_t side;            ///< Square image width and height in pixels.
    std::size_t count;           ///< Number of sections declared in the main header.
    std::size_t bytes_per_pixel; ///< Width of an encoded real-space sample.
    int mode;                    ///< MRC pixel mode from the header.
    std::uintmax_t start;        ///< Byte offset of section zero after both headers.
    std::uintmax_t length;       ///< Actual file length in bytes.
    bool swap;                   ///< Whether multi-byte samples require byte swapping.

    /// @return Number of bytes occupied by one uncompressed image section.
    std::uintmax_t plane_bytes() const { return side * side * bytes_per_pixel; }
};

/// One selected image and its geometry, shared by all input methods.
struct Particle {
    std::filesystem::path path;               ///< Resolved path to the MRC image or stack.
    std::size_t section;     ///< Zero-based section index in this file.
    Isometry matrix;         ///< Centered rotation and translation; XMD rows carry negated alignment shifts.
    bool standalone = false; ///< An unindexed XMD reference requires a single-section file.
};


/// Validate a nonempty selection of zero-based indices against its source count.
void check_selection(Subset indices, std::size_t count);
/// Check finiteness, the homogeneous last row and a right-handed orthonormal rotation.
void validate_matrix(const Isometry& m);
/// Parse selected STAR rows, preserving order and duplicates. Read shiftZ for 3D geometry.
std::vector<Particle> read_xmd(const std::filesystem::path& metadata, Subset indices, bool volume_geometry);
/// Inspect a cubic, standalone MRC or real-space SPIDER volume and verify its data bounds.
Stack inspect_volume(const std::filesystem::path& path);
/// Read one previously inspected cube in x-fastest order into side³ floats.
void read_volume(const std::filesystem::path& path, const Stack& layout, float* dst);
}
