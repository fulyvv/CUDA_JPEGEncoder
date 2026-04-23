cmake_minimum_required(VERSION 3.18)
project(cuda_jpeg_encoder LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ------------------------------------------------------------------
# Compiler flags
# ------------------------------------------------------------------
if(MSVC)
    # CUDA 12+ with CCCL requires /Zc:preprocessor on MSVC
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>")
endif()

# ------------------------------------------------------------------
# Main executable
# ------------------------------------------------------------------
add_executable(jpeg_encoder
    src/main.cu
    src/kernels/jpeg_encoder.cu
    src/kernels/huffman_gpu.cu
    src/io/bmp_reader.cpp
    src/io/jpeg_writer.cpp
)

target_include_directories(jpeg_encoder PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

set_target_properties(jpeg_encoder PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

# ------------------------------------------------------------------
# Benchmark executable (30-run in-process)
# ------------------------------------------------------------------
add_executable(benchmark
    src/main_benchmark.cu
    src/kernels/jpeg_encoder.cu
    src/kernels/huffman_gpu.cu
    src/io/bmp_reader.cpp
    src/io/jpeg_writer.cpp
)
target_include_directories(benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

# ------------------------------------------------------------------
# Unit tests
# ------------------------------------------------------------------
add_executable(test_colorconv
    tests/test_colorconv.cu
    src/kernels/jpeg_encoder.cu
    src/io/bmp_reader.cpp
    src/io/jpeg_writer.cpp
)
target_include_directories(test_colorconv PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

add_executable(test_dct
    tests/test_dct.cu
    src/kernels/jpeg_encoder.cu
)
target_include_directories(test_dct PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

add_executable(test_huffman
    tests/test_huffman.cu
    src/kernels/jpeg_encoder.cu
    src/kernels/huffman_gpu.cu
)
target_include_directories(test_huffman PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
