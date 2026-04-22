# CUDA JPEG Encoder

A complete **Baseline Sequential JPEG encoder** implemented in CUDA/C++. It reads 24-bit BGR BMP images and outputs standard JPEG files, with all compute-intensive steps (color conversion, chroma downsampling, DCT, quantization, ZigZag, and Huffman entropy encoding) executed on the GPU.

## Features

- **Pure GPU pipeline** for compute-heavy stages
  - RGB -> YCbCr color conversion
  - 4:2:0 chroma downsampling
  - AAN fast 8x8 DCT
  - Quantization + ZigZag reordering (merged into a single kernel)
  - Per-MCU Huffman entropy encoding (DC/AC, luma/chroma)
- **CPU file assembly** with proper bit-level stream compaction and 0xFF stuffing
- **Standard JPEG compliance**: SOI, APP0 (JFIF), DQT, SOF0, DHT, SOS, EOI
- **No external dependencies** (no OpenCV, no libjpeg)

## Project Structure

```
cuda_jpeg_encoder/
├── CMakeLists.txt
├── README.md
├── src/
│   ├── main.cu                  # End-to-end pipeline
│   ├── kernels/
│   │   ├── jpeg_encoder.cuh     # DCT / quant / ZigZag kernels
│   │   ├── jpeg_encoder.cu
│   │   ├── huffman_gpu.cuh      # GPU Huffman encoder
│   │   └── huffman_gpu.cu
│   └── io/
│       ├── bmp_reader.h/.cpp    # BMP loader (pure C++)
│       └── jpeg_writer.h/.cpp   # JPEG marker writer
├── tests/
│   ├── test_colorconv.cu        # Validate YCbCr conversion
│   ├── test_dct.cu              # Validate DCT + quantization
│   └── test_huffman.cu          # Validate Huffman bitstream
├── scripts/
│   ├── verify_output.py         # Parse and verify JPEG structure
│   └── verify_jpeg.py           # Reference encoder script
└── docs/
    ├── project_report.md        # Architecture & design decisions
    └── test_report.md           # Test results & benchmarks
```

## Requirements

- CMake >= 3.18
- CUDA Toolkit >= 11.0 (tested with CUDA 12.x)
- C++17 compatible host compiler
  - **Windows**: Visual Studio 2019/2022 or Build Tools
  - **Linux**: GCC >= 7

## Build

```bash
# Create build directory
mkdir build && cd build

# Configure
cmake ..

# Build
 cmake --build . --config Release
```

On Windows with MSVC you may need to specify the CUDA host compiler:
```bash
cmake .. -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.x/bin/nvcc.exe"
cmake --build . --config Release
```

## Usage

```bash
# Encode a BMP image (dimensions must be multiples of 16)
./jpeg_encoder path/to/input.bmp path/to/output.jpg

# Default (uses ../bgr8.bmp -> output.jpg)
./jpeg_encoder
```

## Tests

After building, run the unit tests:

```bash
./test_colorconv   # GPU vs CPU YCbCr comparison
./test_dct         # DCT on a uniform 8x8 block
./test_huffman     # Huffman encode a single MCU
```

## Performance (Reference)

| Input | Output | PSNR | Time* |
|-------|--------|------|-------|
| 2048 x 2048 BMP | ~136 KB JPEG | **35.45 dB** | ~0.22 s |

\* Includes file I/O and CUDA context initialization on Windows 11 + CUDA 12.x.

## Architecture Highlights

### Why GPU Huffman + CPU bitstream compaction?

Huffman encoding itself is highly parallelizable per MCU, but the resulting variable-length bitstream must form a **single continuous entropy-coded segment**. Concatenating per-MCU buffers at byte granularity would insert spurious padding bits between MCUs, corrupting the stream. We keep Huffman on GPU (parallel per MCU) and perform bit-level compaction on CPU, followed by global byte-alignment and 0xFF stuffing.

### DC Differential Preprocessing

DC prediction is inherently serial across the scan order. A small GPU kernel preprocesses DC coefficients into differences **in MCU scan order** before Huffman encoding, so each MCU can then be encoded independently with `last_dc = 0`.

## Known Limitations

- Image dimensions must be multiples of **16** (no padding logic yet)
- Only **Baseline Sequential DCT** mode is supported
- Only **4:2:0** chroma subsampling
- Quality factor is fixed (standard JPEG quantization tables)

## License

MIT License (or specify your preferred license)
