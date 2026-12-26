cmake_minimum_required(VERSION 3.25)
project(cryomd_reconstruction VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CRYOMD_ENABLE_CUDA "Build CUDA acceleration when the toolkit is available" ON)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_path(FFTW3F_INCLUDE_DIR fftw3.h REQUIRED)
find_library(FFTW3F_LIBRARY fftw3f REQUIRED)
if(CRYOMD_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
    endif()
endif()

add_library(cryomd src/io.cpp src/cpu.cpp src/dispatch.cpp)
target_include_directories(cryomd PRIVATE ${FFTW3F_INCLUDE_DIR})
target_link_libraries(cryomd PUBLIC Eigen3::Eigen PRIVATE
    "$<BUILD_INTERFACE:${FFTW3F_LIBRARY}>" "$<INSTALL_INTERFACE:cryomd::fftw3f>")
if(CRYOMD_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    target_sources(cryomd PRIVATE src/reconstruction.cu)
    target_compile_definitions(cryomd PRIVATE CRYOMD_HAS_CUDA)
    target_link_libraries(cryomd PRIVATE CUDA::cufft CUDA::cudart)
endif()
target_include_directories(cryomd PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(cryomd PUBLIC cxx_std_23)
set_target_properties(cryomd PROPERTIES CUDA_RUNTIME_LIBRARY Shared CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
                      CXX_EXTENSIONS OFF CUDA_EXTENSIONS OFF)

set_target_properties(cryomd PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
set(cryomd_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/cryomd")
install(TARGETS cryomd EXPORT cryomdTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/cryomd DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT cryomdTargets NAMESPACE cryomd:: DESTINATION "${cryomd_cmake_dir}")

set(CRYOMD_STATIC_PACKAGE OFF)
if(NOT BUILD_SHARED_LIBS)
    set(CRYOMD_STATIC_PACKAGE ON)
endif()
set(CRYOMD_PACKAGE_HAS_CUDA OFF)
if(CRYOMD_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    set(CRYOMD_PACKAGE_HAS_CUDA ON)
endif()
configure_package_config_file(cmake/cryomdConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/cryomdConfig.cmake" INSTALL_DESTINATION "${cryomd_cmake_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/cryomdConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cryomdConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/cryomdConfigVersion.cmake"
        DESTINATION "${cryomd_cmake_dir}")

include(CTest)
if(BUILD_TESTING)
    add_executable(geometry_test tests/geometry.cpp src/io.cpp)
    target_include_directories(geometry_test PRIVATE include src)
    target_link_libraries(geometry_test PRIVATE Eigen3::Eigen)
    target_compile_features(geometry_test PRIVATE cxx_std_23)
    add_test(NAME geometry COMMAND geometry_test)

    add_executable(numerics_test tests/numerics.cpp)
    target_link_libraries(numerics_test PRIVATE cryomd)
    add_test(NAME numerics_cpu COMMAND numerics_test cpu)
    add_test(NAME cuda_unavailable COMMAND numerics_test cuda-unavailable)
    set_tests_properties(cuda_unavailable PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")
    if(CRYOMD_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
        target_compile_definitions(numerics_test PRIVATE CRYOMD_TEST_CUDA)
        target_link_libraries(numerics_test PRIVATE CUDA::cudart)
        add_test(NAME numerics_cuda COMMAND numerics_test cuda)
        set_tests_properties(numerics_cuda PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/reconstruct_xmd.cpp")
    add_executable(reconstruct_xmd EXCLUDE_FROM_ALL examples/reconstruct_xmd.cpp)
    target_link_libraries(reconstruct_xmd PRIVATE cryomd)
endif()

find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
    set(DOXYGEN_USE_MDFILE_AS_MAINPAGE README.md)
    set(DOXYGEN_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/docs")
    set(DOXYGEN_FILE_PATTERNS "*.md" "*.hpp" "*.cpp" "*.cu")
    set(DOXYGEN_EXTENSION_MAPPING "cu=C++")
    set(DOXYGEN_EXTRACT_ANON_NSPACES YES)
    set(DOXYGEN_EXTRACT_STATIC YES)
    set(DOXYGEN_PREDEFINED "__global__=" "__device__=")
    set(DOXYGEN_GENERATE_LATEX NO)
    set(DOXYGEN_HAVE_DOT NO)
    set(DOXYGEN_QUIET YES)
    doxygen_add_docs(docs README.md include src examples tests)
endif()
