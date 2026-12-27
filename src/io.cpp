/** @file
 * @brief Selected-particle input from Xmipp STAR tables and real-valued MRC stacks, and MRC export.
 */
#include "dispatch.hpp"
#include "io.hpp"
#include <cryomd/projection.hpp>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>

namespace cryomd {
using detail::io::check_selection;
using detail::io::Particle;
using detail::io::Stack;
using detail::io::validate_matrix;
namespace {
/// Filesystem path used for metadata, stack and volume files.
using Path = std::filesystem::path;
/// Fixed MRC header preceding the optional extended header and section data.
using Header = std::array<char, 1024>;

/** @brief Read an unaligned scalar from its byte representation.
 * @tparam T Trivially copyable MRC scalar type.
 * @param bytes Address of at least sizeof(T) readable bytes.
 * @param swap Whether the file byte order differs from native byte order.
 * @return Decoded native value.
 */
template <class T>
T decode(const char* bytes, bool swap) {
  std::array<char, sizeof(T)> data{};
  std::memcpy(data.data(), bytes, data.size());
  if (swap) std::reverse(data.begin(), data.end());
  return std::bit_cast<T>(data);
}

/** @brief Store a scalar in a native-endian MRC header.
 * @tparam T Trivially copyable MRC scalar type.
 * @param header Destination header.
 * @param offset Byte position of a field large enough for the value.
 * @param value Native value to store.
 */
template <class T>
void encode(Header& header, std::size_t offset, T value) {
  std::memcpy(header.data() + offset, &value, sizeof(value));
}

/** @brief Read the fixed 1024-byte prefix of an MRC or SPIDER file.
 * @param path MRC or MRCS file containing square sections in X/Y/Z axis order.
 * @return Unmodified header bytes.
 * @throws std::runtime_error If the header is unreadable.
 */
Header read_header(const Path& path) {
  Header h;
  std::ifstream in(path, std::ios::binary);
  if (!in.read(h.data(), h.size()))
    throw std::runtime_error("Cannot read volume header: " + path.string());
  return h;
}

/// Decode a real-valued MRC stack header and inspect the physical file length.
Stack inspect_mrc(const Path& path, const Header& h) {
  bool big = h[212] == 0x11 && h[213] == 0x11;
  bool swap = big != (std::endian::native == std::endian::big);
  auto field = [&](int offset) { return decode<std::int32_t>(&h[offset], swap); };
  int nx = field(0), ny = field(4), nz = field(8), mode = field(12), ext = field(92);
  if (nx < 1 || nx != ny || nz < 1 || ext < 0)
    throw std::runtime_error("Invalid square image stack dimensions: " + path.string());
  if (!(field(64) == 1 && field(68) == 2 && field(72) == 3) &&
      !(field(64) == 0 && field(68) == 0 && field(72) == 0))
    throw std::runtime_error("MRC stack requires column/row/section axes X/Y/Z: " + path.string());
  if (mode != 0 && mode != 1 && mode != 2 && mode != 6 && mode != 12)
    throw std::runtime_error("Unsupported real MRC mode: " + std::to_string(mode));
  return {static_cast<std::size_t>(nx),
          static_cast<std::size_t>(nz),
          mode == 0   ? 1u
          : mode == 2 ? 4u
                      : 2u,
          mode,
          1024u + static_cast<std::uintmax_t>(ext),
          std::filesystem::file_size(path),
          swap};
}

/// Read a square real-space image stack. SPIDER stores a header before every image.
Stack inspect_image_stack(const Path& path) {
  const auto h = read_header(path);
  const bool swap = decode<float>(&h[16], true) == 1.f;
  if (std::memcmp(&h[208], "MAP ", 4) == 0 || (!swap && decode<float>(&h[16], false) != 1.f))
    return inspect_mrc(path, h);

  auto word = [&](int index) {
    return static_cast<double>(decode<float>(&h[4 * (index - 1)], swap));
  };
  auto positive_integer = [](double x) {
    return x >= 1 && x <= std::numeric_limits<std::int32_t>::max() && x == std::floor(x);
  };
  const double side = word(12), count = word(26), header = word(22);
  if (!positive_integer(side) || word(2) != side || word(1) != 1 || word(24) <= 0 ||
      !positive_integer(count) || !positive_integer(header) || header < 1024 ||
      word(23) != 4 * side || !positive_integer(word(13)) || header != word(13) * word(23))
    throw std::invalid_argument("Invalid square SPIDER image stack: " + path.string());
  const auto header_bytes = static_cast<std::size_t>(header);
  return {static_cast<std::size_t>(side),
          static_cast<std::size_t>(count),
          4,
          2,
          header_bytes,
          std::filesystem::file_size(path),
          swap,
          header_bytes};
}

}  // namespace

void detail::io::check_selection(Subset indices, std::size_t count) {
  if (count == 0 || (indices && indices->empty()))
    throw std::invalid_argument("At least one particle is required");
  if (indices &&
      std::any_of(indices->begin(), indices->end(), [count](auto i) { return i >= count; }))
    throw std::out_of_range("Particle index out of range");
}

namespace {
/** @brief Check that one selected section exists and fits in the file.
 * @param stack Layout of the file referenced by the particle.
 * @param p Selected particle, including its zero-based section number.
 * @param n Required common side length in pixels.
 * @throws std::invalid_argument For inconsistent dimensions or an unindexed stack reference.
 * @throws std::out_of_range If the section index exceeds the declared depth.
 * @throws std::runtime_error If the selected section extends beyond the file.
 */
void validate_plane(const Stack& stack, const Particle& p, std::size_t n) {
  if (stack.side != n || (p.standalone && stack.count != 1))
    throw std::invalid_argument("Inconsistent image dimensions or missing stack index: " +
                                p.path.string());
  if (p.section >= stack.count)
    throw std::out_of_range("MRC image reference out of range: " + p.path.string());
  if (stack.start > stack.length ||
      (stack.length - stack.start) / stack.record_bytes() <= p.section)
    throw std::runtime_error("Truncated MRC image: " + p.path.string());
}

/** @brief Convert a native-order binary16 bit pattern to float for MRC mode 12.
 * @param bits IEEE 754 binary16 sign, exponent and fraction.
 * @return Expanded value, including signed zero, subnormals, infinities and NaNs.
 */
float decode_half(std::uint16_t bits) {
  const auto exponent = (bits >> 10) & 31;
  const auto fraction = bits & 1023;
  float magnitude;
  if (exponent == 31)
    magnitude =
        fraction ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
  else if (exponent == 0)
    magnitude = std::ldexp(static_cast<float>(fraction), -24);
  else
    magnitude = std::ldexp(static_cast<float>(1024 + fraction), exponent - 25);
  return bits & 0x8000 ? -magnitude : magnitude;
}

/** @brief Seek directly to a selected section and convert its pixels to float.
 * @param in Binary input stream for the stack.
 * @param stack Validated header and file bounds.
 * @param section Zero-based index of a section already checked by validate_plane().
 * @param[out] dst Row-major destination with space for one square image.
 * @param[in,out] buffer Reusable storage for byte swapping or pixel-type conversion.
 * @throws std::runtime_error If the selected bytes cannot be read.
 */
void read_plane(std::ifstream& in, const Stack& stack, std::size_t section, float* dst,
                std::vector<char>& buffer) {
  in.seekg(static_cast<std::streamoff>(stack.start + section * stack.record_bytes() +
                                       stack.sectionHeaderBytes));
  auto pixels = stack.side * stack.side;
  if (stack.mode == 2 && !stack.swap) {
    in.read(reinterpret_cast<char*>(dst), pixels * sizeof(float));
  } else {
    buffer.resize(stack.plane_bytes());
    in.read(buffer.data(), buffer.size());
    for (std::size_t i = 0; in && i < pixels; ++i) {
      const char* p = buffer.data() + i * stack.bytes_per_pixel;
      switch (stack.mode) {
        case 0:
          dst[i] = decode<std::int8_t>(p, false);
          break;
        case 1:
          dst[i] = decode<std::int16_t>(p, stack.swap);
          break;
        case 2:
          dst[i] = decode<float>(p, stack.swap);
          break;
        case 6:
          dst[i] = decode<std::uint16_t>(p, stack.swap);
          break;
        case 12:
          dst[i] = decode_half(decode<std::uint16_t>(p, stack.swap));
          break;
      }
    }
  }
  if (!in) throw std::runtime_error("Cannot read selected MRC image");
}

}  // namespace

void detail::io::validate_matrix(const Isometry& m) {
  constexpr double eps = 1e-5;
  if (!std::all_of(m.begin(), m.end(), [](double v) { return std::isfinite(v); }) ||
      std::abs(m[12]) > eps || std::abs(m[13]) > eps || std::abs(m[14]) > eps ||
      std::abs(m[15] - 1) > eps)
    throw std::invalid_argument("Expected a finite homogeneous isometry");
  for (int a = 0; a < 3; ++a) {
    for (int b = a; b < 3; ++b) {
      double dot = 0;
      for (int j = 0; j < 3; ++j) dot += m[4 * a + j] * m[4 * b + j];
      if (!(std::abs(dot - (a == b)) <= eps))
        throw std::invalid_argument("Rotation rows must be orthonormal");
    }
  }
  double det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
               m[2] * (m[4] * m[9] - m[5] * m[8]);
  if (det < 0) throw std::invalid_argument("Rotation must be right-handed");
}

namespace {
/** @brief Extract the detector basis and reduce translations modulo the padded FFT period.
 * @param m Validated world-to-detector isometry, with translations in pixels.
 * @param n Unpadded image side length. The Fourier phase has period 2n in detector pixels.
 * @return Single-precision basis and in-plane displacement used by the reconstruction backend.
 */
detail::Pose matrix_pose(const Isometry& m, std::size_t n) {
  detail::Pose p{};
  for (int i = 0; i < 3; ++i) {
    p.row0[i] = static_cast<float>(m[i]);
    p.row1[i] = static_cast<float>(m[4 + i]);
  }
  p.dx = static_cast<float>(std::remainder(m[3], 2. * n));
  p.dy = static_cast<float>(std::remainder(m[7], 2. * n));
  return p;
}

/** @brief Validate the selected geometry and stream batches to the reconstruction backend.
 * @param particles Selected image references and poses in requested processing order.
 * @param backend Execution backend requested by the caller.
 * @param threadsPerBlock CUDA thread block size override. Zero uses the defaults.
 * @param stacks Optional previously inspected headers, indexed by path.
 * @return Centered cubic reconstruction.
 */
Volume run(int threadsPerBlock, Backend backend, const std::vector<Particle>& particles,
           std::map<Path, Stack> stacks = {}) {
  std::size_t n = 0;
  for (const auto& p : particles) {
    auto it = stacks.find(p.path);
    if (it == stacks.end()) it = stacks.emplace(p.path, inspect_image_stack(p.path)).first;
    if (n == 0) n = it->second.side;
    validate_plane(it->second, p, n);
    validate_matrix(p.matrix);
  }
  std::ifstream in;
  Path open_path;
  std::vector<char> buffer;
  return detail::reconstruct_selected(threadsPerBlock, backend, n, particles.size(),
                                      [&](auto first, auto count, float* dst, detail::Pose* poses) {
                                        for (std::size_t i = 0; i < count; ++i) {
                                          const auto& p = particles[first + i];
                                          if (open_path != p.path) {
                                            in = std::ifstream(p.path, std::ios::binary);
                                            open_path = p.path;
                                          }
                                          read_plane(in, stacks.at(p.path), p.section,
                                                     dst + i * n * n, buffer);
                                          poses[i] = matrix_pose(p.matrix, n);
                                        }
                                      });
}

/** @brief Read one whitespace-delimited or quoted STAR value, skipping line comments.
 * @param in Xmipp metadata input.
 * @param[out] value Token contents without surrounding quotes.
 * @return True when a token was read, false at end of input or on stream failure.
 * @throws std::invalid_argument If a quoted token has no closing delimiter.
 */
bool token(std::istream& in, std::string& value) {
  while (in >> std::ws && in.peek() == '#')
    in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  if (!in || in.peek() == std::char_traits<char>::eof()) return false;
  char c = static_cast<char>(in.peek());
  if (c == '\'' || c == '"') {
    in.get();
    if (!std::getline(in, value, c) || in.eof())
      throw std::invalid_argument("Unterminated quoted XMD value");
    return true;
  }
  return static_cast<bool>(in >> value);
}

/** @brief Parse a finite numeric field and require the entire token to be consumed.
 * @param s Text from a single metadata field.
 * @return Parsed double.
 * @throws std::invalid_argument For malformed or nonfinite values.
 * @throws std::out_of_range For values outside the conversion range.
 */
double number(const std::string& s) {
  std::size_t consumed;
  double v = std::stod(s, &consumed);
  if (consumed != s.size() || !std::isfinite(v))
    throw std::invalid_argument("Invalid XMD number: " + s);
  return v;
}

/** @brief Resolve an Xmipp image reference and convert its alignment geometry.
 * @param parent Metadata directory for resolving relative image paths.
 * @param cols Mapping from STAR column label to zero-based column index.
 * @param row Field values from one selected particle row.
 * @param volume_geometry Include the Z alignment shift for volume sampling.
 * @return Image path, zero-based section and world-to-detector transform. Its in-plane displacement
 *         is the negative of the Xmipp alignment shift.
 */
Particle particle_from_row(const Path& parent, const std::map<std::string, std::size_t>& cols,
                           const std::vector<std::string>& row, bool volume_geometry) {
  auto field = [&](const char* name, double fallback = 0.) {
    auto it = cols.find(name);
    return it == cols.end() ? fallback : number(row[it->second]);
  };
  if (field("_flip") != 0 || field("_scale", 1) != 1)
    throw std::invalid_argument("XMD particle has non-rigid image geometry");
  auto radians = [&](const char* label) {
    return std::remainder(field(label), 360.) * (std::numbers::pi / 180.);
  };
  double a = radians("_angleRot"), b = radians("_angleTilt"), g = radians("_anglePsi");
  double ca = std::cos(a), sa = std::sin(a), cb = std::cos(b), sb = std::sin(b);
  double cg = std::cos(g), sg = std::sin(g);
  Isometry m = {cg * cb * ca - sg * sa,
                cg * cb * sa + sg * ca,
                -cg * sb,
                -field("_shiftX"),
                -sg * cb * ca - cg * sa,
                -sg * cb * sa + cg * ca,
                sg * sb,
                -field("_shiftY"),
                sb * ca,
                sb * sa,
                cb,
                volume_geometry ? -field("_shiftZ") : 0,
                0,
                0,
                0,
                1};
  const auto& ref = row[cols.at("_image")];
  const auto at = ref.find('@');
  std::size_t section = 0;
  if (at != std::string::npos) {
    auto [end, error] = std::from_chars(ref.data(), ref.data() + at, section);
    if (error != std::errc{} || end != ref.data() + at || section == 0)
      throw std::invalid_argument("Invalid one-based XMD image reference: " + ref);
    --section;
  }
  Path path = at == std::string::npos ? ref : ref.substr(at + 1);
  if (path.empty()) throw std::invalid_argument("Empty XMD image path");
  return {parent / path, section, m, at == std::string::npos};
}
}  // namespace

Stack detail::io::inspect_volume(const std::filesystem::path& path) {
  const auto h = read_header(path);
  const bool native_spider = decode<float>(&h[16], false) == 3.f;
  const bool swapped_spider = decode<float>(&h[16], true) == 3.f;
  Stack layout{};
  if (std::memcmp(&h[208], "MAP ", 4) == 0 || (!native_spider && !swapped_spider)) {
    layout = inspect_mrc(path, h);
  } else {
    // SPIDER numbers its 32-bit floating-point header words from one.
    auto word = [&](int i) {
      return static_cast<double>(decode<float>(&h[4 * (i - 1)], swapped_spider));
    };
    const double n = word(12), header_bytes = word(22);
    if (!(n >= 1 && n <= std::numeric_limits<std::int32_t>::max() && std::floor(n) == n) ||
        word(1) != n || word(2) != n || word(24) != 0 || word(23) != 4 * n ||
        !(header_bytes >= 1024 && header_bytes <= std::numeric_limits<std::int32_t>::max()) ||
        word(13) != std::floor(word(13)) || header_bytes != word(13) * word(23))
      throw std::invalid_argument("Invalid standalone cubic SPIDER volume: " + path.string());
    auto side = static_cast<std::size_t>(n);
    layout = {side,
              side,
              4,
              2,
              static_cast<std::uintmax_t>(header_bytes),
              std::filesystem::file_size(path),
              swapped_spider};
  }
  if (layout.side != layout.count)
    throw std::invalid_argument("Expected a cubic volume: " + path.string());
  if (layout.start > layout.length ||
      (layout.length - layout.start) / layout.plane_bytes() < layout.side)
    throw std::runtime_error("Truncated volume: " + path.string());
  return layout;
}

void detail::io::read_volume(const std::filesystem::path& path, const Stack& layout, float* dst) {
  std::ifstream in(path, std::ios::binary);
  if (layout.mode == 2 && !layout.swap) {
    in.seekg(static_cast<std::streamoff>(layout.start));
    if (!in.read(reinterpret_cast<char*>(dst), layout.count * layout.plane_bytes()))
      throw std::runtime_error("Cannot read volume: " + path.string());
  } else {
    std::vector<char> buffer;
    for (std::size_t z = 0; z < layout.count; ++z)
      read_plane(in, layout, z, dst + z * layout.side * layout.side, buffer);
  }
}

Volume reconstruct(std::span<const Projection> particles,
                   std::span<const std::filesystem::path> stacks, double pixelSizeAngstrom,
                   Backend backend) {
  return reconstruct(particles, stacks, pixelSizeAngstrom, backend, 0);
}

Volume reconstruct(std::span<const Projection> particles,
                   std::span<const std::filesystem::path> stacks, double pixelSizeAngstrom,
                   Backend backend, int threadsPerBlock) {
  if (particles.empty()) throw std::invalid_argument("At least one projection is required");
  if (!std::isfinite(pixelSizeAngstrom) || pixelSizeAngstrom <= 0)
    throw std::invalid_argument("Pixel size must be finite and positive");

  std::vector<Particle> selected;
  selected.reserve(particles.size());
  for (const auto& p : particles) {
    if (p.stackIndex >= stacks.size())
      throw std::out_of_range("Projection stack index out of range");
    Isometry m{};
    for (int row = 0; row < 3; ++row)
      for (int col = 0; col < 3; ++col) m[4 * row + col] = p.modelToCamera(row, col);
    m[3] = p.shiftPixels.x();
    m[7] = p.shiftPixels.y();
    m[15] = 1;
    selected.push_back({stacks[p.stackIndex], p.sliceIndex, m});
  }
  auto volume = run(threadsPerBlock, backend, selected);
  volume.pixelSizeAngstrom = pixelSizeAngstrom;
  return volume;
}

Volume reconstruct(const std::filesystem::path& stack, std::span<const Isometry> poses,
                   Backend backend, Subset indices) {
  return reconstruct(stack, poses, backend, indices, 0);
}

Volume reconstruct(const std::filesystem::path& stack, std::span<const Isometry> poses,
                   Backend backend, Subset indices, int threadsPerBlock) {
  const auto info = inspect_image_stack(stack);
  if (info.count != poses.size())
    throw std::invalid_argument("Pose count differs from MRC section count");
  check_selection(indices, poses.size());
  std::vector<Particle> particles;
  const auto count = indices ? indices->size() : poses.size();
  particles.reserve(count);
  for (std::size_t j = 0; j < count; ++j) {
    auto i = indices ? (*indices)[j] : j;
    particles.push_back({stack, i, poses[i]});
  }
  return run(threadsPerBlock, backend, particles, {{stack, info}});
}

std::vector<Particle> detail::io::read_xmd(const std::filesystem::path& metadata, Subset indices,
                                           bool volume_geometry) {
  std::ifstream input(metadata);
  if (!input) throw std::runtime_error("Cannot open XMD file: " + metadata.string());
  // Map each requested row to its destination(s), preserving order and duplicates.
  std::vector<std::pair<std::size_t, std::size_t>> selected;
  if (indices) {
    for (std::size_t i = 0; i < indices->size(); ++i) selected.emplace_back((*indices)[i], i);
    std::sort(selected.begin(), selected.end());
  }
  std::vector<Particle> particles(selected.size());
  std::string word;
  bool more = token(input, word);
  while (more) {
    if (word != "loop_") {
      more = token(input, word);
      continue;
    }
    std::map<std::string, std::size_t> cols;
    more = token(input, word);
    while (more && word.starts_with('_')) {
      if (!cols.emplace(word, cols.size()).second)
        throw std::invalid_argument("Duplicate XMD column: " + word);
      more = token(input, word);
    }
    if (!cols.contains("_image")) continue;
    for (auto* label : {"_angleRot", "_angleTilt", "_anglePsi"})
      if (!cols.contains(label))
        throw std::invalid_argument(std::string("Missing XMD column: ") + label);
    std::vector<std::string> row(cols.size());
    std::size_t count = 0, next = 0;
    while (more && !word.starts_with("data_") && word != "loop_" && word != "stop_") {
      row[0] = word;
      for (std::size_t i = 1; i < row.size(); ++i)
        if (!token(input, row[i])) throw std::invalid_argument("Incomplete XMD row");
      if (!indices || (next < selected.size() && selected[next].first == count)) {
        auto p = particle_from_row(metadata.parent_path(), cols, row, volume_geometry);
        if (!indices)
          particles.push_back(std::move(p));
        else
          while (next < selected.size() && selected[next].first == count)
            particles[selected[next++].second] = p;
      }
      ++count;
      more = token(input, word);
    }
    check_selection(indices, count);
    return particles;
  }
  throw std::invalid_argument("No XMD particle loop with _image column");
}

Volume reconstruct(const std::filesystem::path& metadata, Backend backend, Subset indices) {
  return reconstruct(metadata, backend, indices, 0);
}

Volume reconstruct(const std::filesystem::path& metadata, Backend backend, Subset indices,
                   int threadsPerBlock) {
  return run(threadsPerBlock, backend, detail::io::read_xmd(metadata, indices, false));
}

void write_mrc(const std::filesystem::path& path, const Volume& volume) {
  const auto n = volume.size;
  const auto count = volume.voxels.size();
  if (!n || n > std::numeric_limits<std::int32_t>::max() || count / n / n != n ||
      count != n * n * n)
    throw std::invalid_argument("Invalid cubic volume dimensions");
  const double cell_length = n * volume.pixelSizeAngstrom;
  if (!(cell_length > 0 && cell_length <= std::numeric_limits<float>::max()) ||
      static_cast<float>(cell_length) == 0)
    throw std::invalid_argument("MRC cell length must be positive and representable in float32");
  auto dim = static_cast<std::int32_t>(n);
  Header h{};
  double mean = 0, sum2 = 0;
  float low = volume.voxels[0], high = low;
  std::size_t seen = 0;
  for (float x : volume.voxels) {
    if (!std::isfinite(x)) throw std::invalid_argument("Cannot export non-finite voxels");
    low = std::min(low, x);
    high = std::max(high, x);
    double delta = x - mean;
    mean += delta / static_cast<double>(++seen);
    sum2 += delta * (x - mean);
  }
  for (int i = 0; i < 3; ++i) {
    encode(h, 4 * i, dim);
    encode(h, 28 + 4 * i, dim);
    encode(h, 40 + 4 * i, static_cast<float>(cell_length));
    encode(h, 52 + 4 * i, 90.f);
    encode(h, 64 + 4 * i, static_cast<std::int32_t>(i + 1));
  }
  encode(h, 12, std::int32_t{2});
  encode(h, 76, low);
  encode(h, 80, high);
  encode(h, 84, static_cast<float>(mean));
  encode(h, 88, std::int32_t{1});
  encode(h, 108, std::int32_t{20140});
  std::memcpy(h.data() + 208, "MAP ", 4);
  h[212] = std::endian::native == std::endian::little ? 0x44 : 0x11;
  h[213] = std::endian::native == std::endian::little ? 0x41 : 0x11;
  encode(h, 216, static_cast<float>(std::sqrt(sum2 / static_cast<double>(count))));
  std::ofstream out(path, std::ios::binary);
  out.write(h.data(), h.size());
  out.write(reinterpret_cast<const char*>(volume.voxels.data()), count * sizeof(float));
  out.close();
  if (!out) throw std::runtime_error("Cannot write MRC volume: " + path.string());
}
}  // namespace cryomd
