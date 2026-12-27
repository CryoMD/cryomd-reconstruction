/// @file
/// @brief Shared volume, image-reference and Xmipp metadata input routines.

#pragma once

#include <cryomd/reconstruction.hpp>
#include <cstdint>

/// Internal readers for selected particles and standalone volumes.
namespace cryomd::detail::io {

/// Layout and file bounds used to locate and validate individual image sections.
struct Stack {
  std::size_t side;             ///< Square image width and height in pixels.
  std::size_t count;            ///< Number of sections declared in the main header.
  std::size_t bytes_per_pixel;  ///< Width of an encoded real-space sample.
  int mode;                     ///< MRC pixel mode from the header.
  std::uintmax_t start;         ///< Byte offset of section zero after both headers.
  std::uintmax_t length;        ///< Actual file length in bytes.
  bool swap;                    ///< Whether multi-byte samples require byte swapping.

  std::size_t sectionHeaderBytes = 0;  ///< SPIDER header preceding each image payload.

  /// @return Byte distance between consecutive image records.
  std::size_t record_bytes() const { return sectionHeaderBytes + plane_bytes(); }

  /// @return Number of bytes occupied by one uncompressed image section.
  std::uintmax_t plane_bytes() const { return side * side * bytes_per_pixel; }
};

/// One selected image and its geometry, shared by all input methods.
struct Particle {
  std::filesystem::path path;  ///< Resolved path to the MRC image or stack.
  std::size_t section;         ///< Zero-based section index in this file.
  Isometry matrix;  ///< Centered rotation and translation; XMD rows carry negated alignment shifts.
  bool standalone = false;  ///< An unindexed XMD reference requires a single-section file.
};


/// Validate a nonempty selection of zero-based indices against its source count.
/// @param indices Optional indices in processing order.
/// @param count Source particle count.
/// @throws std::invalid_argument For an empty source or selection.
/// @throws std::out_of_range For an index outside the source.
void check_selection(Subset indices, std::size_t count);

/// Check finiteness, the homogeneous last row and a right-handed orthonormal rotation.
/// @param m Row-major homogeneous transform acting on column vectors.
/// @throws std::invalid_argument For nonfinite values or a non-rigid transform.
void validate_matrix(const Isometry& m);

/// Parse selected STAR rows, preserving order and duplicates. Read shiftZ for 3D geometry.
/// @param metadata Path to the Xmipp metadata file.
/// @param indices Optional zero-based row indices.
/// @param volume_geometry Include the Z shift when building volume transforms.
/// @return Selected records with image paths resolved relative to the metadata file.
std::vector<Particle> read_xmd(const std::filesystem::path& metadata, Subset indices,
                               bool volume_geometry);

/// Inspect a cubic, standalone MRC or real-space SPIDER volume and verify its data bounds.
/// @param path Input file containing one cube.
/// @return Validated storage layout for read_volume().
/// @throws std::runtime_error If the file cannot be read or is truncated.
Stack inspect_volume(const std::filesystem::path& path);

/// Read one previously inspected cube in x-fastest order into side³ floats.
/// @param path Inspected volume file.
/// @param layout Layout obtained from inspect_volume() for this file.
/// @param[out] dst Caller-owned buffer for side³ float samples.
/// @throws std::runtime_error If a selected section cannot be read.
void read_volume(const std::filesystem::path& path, const Stack& layout, float* dst);

}  // namespace cryomd::detail::io
