/** @file
 *  @brief Host tests of image loading, pose conversion, index validation, and MRC export.
 */
#include "fixtures.hpp"
#include "dispatch.hpp"
#include <iostream>

namespace {
/// Packed image pixels returned by the most recent batch loader.
std::vector<float> captured;
/// Detector poses returned alongside the captured images.
std::vector<cryomd::detail::Pose> poses;

/// Fail the test if an invalid operation returns normally.
template <class F>
void rejects(F&& operation, const char* message) {
  try {
    operation();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(message);
}
}  // namespace

// Exercise the actual image loader and pose conversion without requiring a GPU.
namespace cryomd::detail {
/// Test substitute for the reconstruction backend. Reads at most two images per call.
Volume reconstruct_selected(int threadsPerBlock, Backend backend, std::size_t n, std::size_t count,
                            const LoadBatch& load) {
  fixture::check(threadsPerBlock == 0, "expected default threadsPerBlock");
  fixture::check(backend == Backend::cpu, "requested CPU backend was not forwarded");
  captured.resize(count * n * n);
  poses.resize(count);
  for (std::size_t first = 0; first < count; first += 2) {
    load(first, std::min(count - first, std::size_t{2}), captured.data() + first * n * n,
         poses.data() + first);
  }
  return {n, {}};
}
}  // namespace cryomd::detail

/// Check the public input and output paths against independently encoded fixtures.
int main() try {
  using namespace fixture;
  Directory dir;
  auto file = dir.path / "stack.mrcs", xmd = dir.path / "particles.xmd";
  std::vector<float> pixels(6 * 16);
  for (std::size_t i = 0; i < pixels.size(); ++i) pixels[i] = float(i) - 6.25f;
  stack(file, 4, 6, pixels);
  std::vector<Isometry> matrices;
  std::ofstream out(xmd);
  xmd_header(out);
  for (int i = 0; i < 6; ++i) {
    Angles a{23. * i, 7. * i, -17. * i};
    matrices.push_back(matrix(a, i + .25, -.5 * i, 123. * i));
    out << i + 1 << '@' << file.string() << ' ' << a.rot << ' ' << a.tilt << ' ' << a.psi << ' '
        << -(i + .25) << ' ' << .5 * i << '\n';
  }
  out.close();
  std::array<std::size_t, 4> selection{5, 0, 3, 5};
  auto verify = [&] {
    check(poses.size() == selection.size(), "wrong selection length");
    for (std::size_t k = 0; k < selection.size(); ++k) {
      auto i = selection[k];
      check(std::equal(pixels.begin() + 16 * i, pixels.begin() + 16 * (i + 1),
                       captured.begin() + 16 * k),
            "wrong selected image");
      const auto& m = matrices[i];
      for (int j = 0; j < 3; ++j)
        check(std::abs(poses[k].row0[j] - m[j]) < 1e-6 &&
                  std::abs(poses[k].row1[j] - m[4 + j]) < 1e-6,
              "detector basis disagrees with matrix");
      check(std::abs(std::remainder(poses[k].dx - m[3], 8.0)) < 1e-6 &&
                std::abs(std::remainder(poses[k].dy - m[7], 8.0)) < 1e-6,
            "detector shifts disagree with matrix");
    }
  };
  cryomd::reconstruct(file, matrices, cryomd::Backend::cpu, selection);
  verify();
  cryomd::reconstruct(xmd, cryomd::Backend::cpu, selection);
  verify();
  cryomd::reconstruct(file, matrices, cryomd::Backend::cpu);
  check(captured == pixels, "all-particle selection");

  // Xmipp-generated SPIDER stack: three 4x4 images containing successive values 0..47.
  auto stk = std::filesystem::path(__FILE__).parent_path() / "data/xmipp_images.stk";
  std::array<std::size_t, 3> slices{2, 0, 2};
  cryomd::reconstruct(stk, std::span(matrices).first(3), cryomd::Backend::cpu, slices);
  for (std::size_t i = 0; i < captured.size(); ++i)
    check(captured[i] == float(16 * slices[i / 16] + i % 16), "SPIDER image payload");
  auto stk_xmd = dir.path / "spider.xmd";
  std::ofstream meta(stk_xmd);
  xmd_header(meta);
  meta << "2@" << stk.string() << " 0 0 0 0 0\n";
  meta.close();
  cryomd::reconstruct(stk_xmd, cryomd::Backend::cpu);
  check(captured.size() == 16 && captured.front() == 16 && captured.back() == 31,
        "SPIDER XMD reference");

  // An unselected reference must never be opened.
  std::ofstream(xmd, std::ios::app) << "1@missing.mrcs 0 0 0 0 0\n";
  cryomd::reconstruct(xmd, cryomd::Backend::cpu, selection);
  verify();
  rejects([&] { cryomd::reconstruct(xmd, cryomd::Backend::cpu); },
          "accepted missing selected reference");
  std::array<std::size_t, 1> outside{9};
  rejects([&] { cryomd::reconstruct(xmd, cryomd::Backend::cpu, outside); },
          "accepted out-of-range metadata index");
  rejects([&] { cryomd::reconstruct(file, matrices, cryomd::Backend::cpu, outside); },
          "accepted out-of-range stack index");
  rejects([&] { cryomd::reconstruct(file, std::span(matrices).first(5), cryomd::Backend::cpu); },
          "accepted wrong pose count");
  std::span<const std::size_t> empty;
  rejects([&] { cryomd::reconstruct(file, matrices, cryomd::Backend::cpu, empty); },
          "accepted empty selection");
  matrices[0][0] = 1.5;
  rejects([&] { cryomd::reconstruct(file, matrices, cryomd::Backend::cpu); },
          "accepted non-rigid transform");

  // A byte-swapped binary16 section following an extended header.
  auto half_file = dir.path / "half.mrc";
  std::array<unsigned char, 1040> bytes{};
  bytes[3] = bytes[7] = 2;  // nx = ny = 2
  bytes[11] = 1;
  bytes[15] = 12;  // nz = 1, mode = binary16
  bytes[67] = 1;
  bytes[71] = 2;
  bytes[75] = 3;
  bytes[95] = 8;  // extended header size
  bytes[212] = bytes[213] = 0x11;
  std::array<unsigned char, 8> half_samples{0x3c, 0x00, 0xc0, 0x00, 0x00, 0x01, 0x00, 0x00};
  std::copy(half_samples.begin(), half_samples.end(), bytes.begin() + 1032);
  std::ofstream(half_file, std::ios::binary)
      .write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  std::array<Isometry, 1> one_pose{matrix({}, 0, 0, 0)};
  cryomd::reconstruct(half_file, std::span<const Isometry>(one_pose), cryomd::Backend::cpu);
  check(captured == std::vector<float>{1.f, -2.f, std::ldexp(1.f, -24), 0.f},
        "binary16 stack decoding");

  cryomd::Volume cube{4, {pixels.begin(), pixels.begin() + 64}};
  auto exported = dir.path / "output.mrc";
  cryomd::write_mrc(exported, cube);
  std::ifstream in(exported, std::ios::binary);
  std::array<std::int32_t, 256> header{};
  in.read(reinterpret_cast<char*>(header.data()), 1024);
  check(header[0] == 4 && header[1] == 4 && header[2] == 4 && header[3] == 2, "export header");
  in.seekg(1024 + header[23]);
  std::vector<float> readback(64);
  in.read(reinterpret_cast<char*>(readback.data()), 256);
  check(in.good() && readback == cube.voxels, "exported voxels");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
