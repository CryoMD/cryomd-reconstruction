# cryomd reconstruction

A Linux C++23 library for reconstructing a cubic density map from square, equally sampled particle images with known poses. All entry points stream selected images through the same Fourier reconstruction method. Each reconstruction requires an explicit backend choice. Select `cpu` for FFTW or `cuda` for CUDA/cuFFT. An unavailable backend raises an exception in C++ and causes the CLI to exit with an error.

## Build and test

Install CMake 3.25+, a C++23 compiler, Eigen 3.3+ headers, and the FFTW3 single-precision development files (`fftw3.h` and `libfftw3f`). The optional GPU backend requires an NVIDIA CUDA toolkit with cuFFT and C++20 device compilation support, plus a compatible GPU and driver at runtime.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CUDA support is detected at configure time. To force a CPU-only build, add `-DCRYOMD_ENABLE_CUDA=OFF` to the configure command. Set `BUILD_SHARED_LIBS=OFF` for a static library or `CMAKE_CUDA_ARCHITECTURES` to target a specific GPU. In a CMake consumer, use `add_subdirectory(path/to/cryomd-reconstruction cryomd-build)` and `target_link_libraries(my_target PRIVATE cryomd)`.

## Install

For a per-user shared installation with the Unix Makefiles generator:

```sh
cmake -S . -B build-install -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX="$HOME/.local"
make -C build-install -j
make -C build-install install
```

With other generators use `cmake --install build-install` after building.
Use `-DBUILD_SHARED_LIBS=OFF` for a static installation.
The installation contains the library, public headers and a CMake package.
Configure a consuming project with `-DCMAKE_PREFIX_PATH="$HOME/.local"` and link it with:

```cmake
find_package(cryomd CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE cryomd::cryomd)
```

## Usage

Build the example CLI and reconstruct all particles in an XMD file. Append zero-based indices after the output path to select particular rows.

```sh
cmake --build build --target reconstruct_xmd -j
./build/reconstruct_xmd --backend cuda particles.xmd density.mrc
./build/reconstruct_xmd --backend cpu particles.xmd subset.mrc 16 3 28
```

The C++ API returns the volume in memory.

```cpp
#include <cryomd/reconstruction.hpp>

void from_metadata() {
    auto volume = cryomd::reconstruct("particles.xmd", cryomd::Backend::cuda);
    cryomd::write_mrc("density.mrc", volume);
}

void from_stack() {
    // Example two-image stack, viewed along world z and world x.
    std::array<cryomd::Isometry, 2> poses{{
        {1,0,0,0,  0,1,0,0,  0,0,1,0,  0,0,0,1},
        {0,0,-1,2, 0,1,0,0,  1,0,0,0,  0,0,0,1}
    }};
    std::array<std::size_t, 1> selected{1};
    auto volume = cryomd::reconstruct("particles.mrcs", poses, cryomd::Backend::cpu, selected);
    float first_voxel = volume.voxels.front();
}
```

The XMD and single-stack overloads accept a zero-based subset in the requested order. Omit it for all particles. An explicitly empty subset or an out-of-range index raises an exception. Repeated indices contribute repeatedly. The matrix count must equal the stack depth, including when a subset is supplied. Image references in XMD use one-based stack numbers, e.g. `000017@stack.mrcs`. Relative paths are resolved from the XMD directory.

Indexed SPIDER float32 image stacks are supported directly, including XMD references such as `000017@particles.stk`. The reader accepts square real-space MRC/MRCS images with standard X/Y/Z axis order and supports modes 0, 1, 2, 6 and 12, extended headers and byte swapping. XMD input uses the first particle loop containing `_image`, requires all three angle columns, and defaults omitted shifts to zero. MRC export writes float32 voxels with the spacing from the returned volume. The XMD and single-stack overloads use unit spacing.

### Several stacks with known poses

Use the Eigen-based overload when the selected images span multiple stacks. Each
entry selects one slice and contributes equally. Supply the common input pixel
size in angstroms. The returned volume and its MRC export retain that spacing.

```cpp
#include <cryomd/projection.hpp>

void from_multiple_stacks() {
    std::array<std::filesystem::path, 2> stacks{"first.mrcs", "second.mrcs"};
    std::array<cryomd::Projection, 2> particles{{
        {0, 3, Eigen::Matrix3d::Identity(), Eigen::Vector2d::Zero()},
        {1, 0, Eigen::Matrix3d::Identity(), Eigen::Vector2d(0.5, -1.0)}
    }};
    auto map = cryomd::reconstruct(particles, stacks, 1.25, cryomd::Backend::cpu);
    cryomd::write_mrc("combined.mrc", map);
}
```

## Geometry

Coordinates follow array indices, with x along columns, y along rows and z along sections. Image and volume origins are at index `floor(N/2)` on each axis. A pose is a row-major homogeneous matrix acting on column vectors of centered coordinates. Its upper block maps a world point to its observed detector position, `q = R p + t`. R is a proper rotation. The projection sums density along detector z. Translations are in pixels at the input sampling rate. Positive tx moves the observed particle toward larger column indices. Changing tz has no effect.

Xmipp angles are in degrees. Using standard right-handed active rotation matrices, the world-to-detector rotation is `Rz(-psi) Ry(-tilt) Rz(-rot)`. Xmipp stores the shift applied to align the observed image, so the equivalent matrix has `tx = -shiftX` and `ty = -shiftY`. The two rotation rows give the world-space directions of the detector frequency axes. A sample at (u,v) maps to `Rᵀ (u,v,0)` after correcting the observed displacement with a positive Fourier phase.

## Reconstruction

Centered, zero-padded images are transformed in batches. The library deposits Fourier samples inside the detector Nyquist circle onto a twice-oversampled Cartesian grid with trilinear weights. It divides by accumulated sampling weight at covered nodes and sets uncovered nodes to zero. Consequently, a limited set of views leaves missing frequencies. The inverse real FFT, centered crop, transform normalization and separable sinc-squared gridding correction produce an N×N×N map. Voxels are stored as `voxels[(z*N + y)*N + x]`. Projection amplitudes are interpreted as sums through the volume.

## Doxygen reference

With Doxygen installed, configure the project and run `cmake --build build --target docs`.
Open `build/docs/html/index.html` for the public API, implementation, CLI, and test descriptions.
The CUDA kernels and cuFFT launch sequence are in `src/reconstruct_cuda.cu`. The FFTW path
is in `src/reconstruct_cpu.cpp`, with backend selection in `src/dispatch.cpp`.

## Reproducing the CPU comparison

Build the example in Release mode with `CRYOMD_ENABLE_CUDA=OFF`. From the directory
containing `particles.xmd` and its stack, time these commands using the same inputs.
Use a fresh output directory and time one warm-up followed by three alternating runs.

```sh
out=$(mktemp -d)
/usr/bin/time -f '%e seconds' /absolute/path/to/build/reconstruct_xmd --backend cpu particles.xmd "$out/cryomd.mrc"
/usr/bin/time -f '%e seconds' xmipp_reconstruct_fourier_accel -i particles.xmd -o "$out/xmipp.mrc" --fast --sym c1 --padding 2 2 --max_resolution 0.5
```

On an Intel Xeon W-10855M, the 500-particle, 128×128 sample took 2.75 s median
with the single-threaded FFTW backend and 5.13 s with Xmipp 3.25.06.0 using
its default CPU settings. These are end-to-end times including MRC export.
Whole-volume Pearson correlation between the 128³ maps was 0.821. The programs
use different gridding kernels; the independent phantom test measures accuracy
against known density.

## Averaging posed subtomograms

Use `<cryomd/subtomogram.hpp>` for an equal-contribution mean of cubic 3D volumes.
For direct poses, each reference voxel at centered coordinates `x` samples the
observed volume at `referenceToParticle * x + shiftVoxels`. Positive Z shift
therefore corrects an observed displacement toward higher section indices.
All three translations are measured in voxels. Input volumes must share their
sampling interval and dimensions.

```cpp
std::array<cryomd::Subtomogram, 2> particles{{
    {"first.mrc", Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero()},
    {"second.vol", Eigen::Matrix3d::Identity(), Eigen::Vector3d(0, 0, 2)}
}};
auto mean = cryomd::average_subtomograms(particles, cryomd::Backend::cuda, 1.25);
cryomd::write_mrc("mean.mrc", mean);
```

For Xmipp metadata use
`average_subtomograms(path, backend, cryomd::TransformDirection::inverse, pixelSizeAngstrom)`.
Let `R` be the rotation from the Xmipp Euler angles and `s = (shiftX, shiftY, shiftZ)`
the stored shift in voxels. For a centered output coordinate `x`, `forward`
samples the input at `R x + s`, and `inverse` samples it at `R x − s`.
With identity rotation and a stored Z shift of +2, the two modes sample at
`z + 2` and `z − 2`, respectively. Shifts are in voxels; convert physical offsets
to voxels before supplying them. Both overloads accept an optional final
zero-based subset.

## CUDA threads per block

Pass the block size as the last argument to tune CryoMD's CUDA kernels for one
call. Where the overload accepts a subset, pass an empty optional (`{}`) to
use every particle.

```cpp
auto volume = cryomd::reconstruct("particles.xmd", cryomd::Backend::cuda, {}, 128);
auto mean = cryomd::average_subtomograms(particles, cryomd::Backend::cuda, 1.25, {}, 64);
```

Omitting the block size or passing zero uses 256 threads for reconstruction
and 128 for subtomogram averaging. A positive override applies to all CryoMD
kernels in that call. cuFFT controls its own launches. CPU calls accept only
the default. Choose a multiple of 32 as a starting point for benchmarking.
