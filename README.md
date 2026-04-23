# CUDA JPEG Encoder

A high-performance Baseline Sequential JPEG encoder implemented in CUDA/C++. All compute-intensive stages run on the GPU, achieving **6x speedup** over the naive baseline.

| | |
|---|---|
| **Encoder** | Baseline Sequential DCT, Huffman |
| **GPU Stages** | Color conversion, chroma subsampling, DCT, quantization, ZigZag, Huffman entropy encoding, bitstream compaction, 0xFF stuffing |
| **Throughput** | ~7.5 ms per 2048x2048 image (RTX 3060 Laptop) |
| **Dependencies** | Zero (no OpenCV, no libjpeg) |

---

## Features

- **Full GPU pipeline** for compute-heavy stages
  - RGB to YCbCr color conversion
  - Configurable chroma subsampling: 4:2:0 / 4:2:2 / 4:4:4
  - AAN fast 8x8 DCT
  - Quantization + ZigZag reordering (fused into a single kernel)
  - Parallel DC differential encoding via GPU prefix sum
  - Per-MCU Huffman entropy encoding with warp-level parallelism
  - **GPU bit-level compaction** and **GPU 0xFF stuffing** via atomic operations and stream compaction
- **Quality factor control** (`-q 1~100`)
- **Arbitrary image dimensions** (auto-padding to MCU boundary)
- **CUDA Event timing** for per-stage profiling
- **In-process benchmark tool** (30-run warmup-excluded statistics)
- **Standard JPEG compliance**: SOI, APP0 (JFIF), DQT, SOF0, DHT, SOS, EOI

---

## Performance

Tested on NVIDIA GeForce RTX 3060 Laptop GPU (130W, WDDM) with a 2048x2048 BGR8 BMP.

| Stage | Baseline | Optimized | Speedup |
|-------|----------|-----------|---------|
| DC Differences | 29.6 ms | 0.3 ms | **99x** |
| Huffman Encode | 1.7 ms | 0.5 ms | **3.4x** |
| Bit Compaction + Stuffing + D->H | 9.6 ms | 1.5 ms | **6.4x** |
| **Total Encode** | **45.9 ms** | **~7.5 ms** | **6.1x** |
| End-to-end (excl. I/O) | ~50 ms | **~6.2 ms** | **8x** |

*End-to-end measured with 30-run in-process benchmark to exclude CUDA context initialization overhead.*

### Sampling Mode Comparison

| Mode | File Size | Encode Time |
|------|-----------|-------------|
| 4:2:0 | ~264 KB | ~7.5 ms |
| 4:2:2 | ~292 KB | ~7.6 ms |
| 4:4:4 | ~348 KB | ~9.6 ms |

---

## Quick Start

### Requirements

- CMake >= 3.18
- CUDA Toolkit >= 11.0 (tested with CUDA 13.2)
- C++17 compatible compiler
  - **Windows**: Visual Studio 2019/2022 or Build Tools
  - **Linux**: GCC >= 7

### Build

```bash
# Clone and enter repository
cd cuda_jpeg_encoder

# Configure and build
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release

# Binaries will be in build/Release/ (Windows) or build/ (Linux)
```

On Windows with MSVC, you may need to specify the CUDA host compiler:

```bash
cmake .. -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/nvcc.exe"
cmake --build . --config Release
```

### Usage

```bash
# Basic usage (uses default ../bgr8.bmp -> output.jpg)
./jpeg_encoder

# Specify input, output, quality, and sampling mode
./jpeg_encoder input.bmp output.jpg 75 420

# Arguments:
#   arg1: input BMP path
#   arg2: output JPEG path
#   arg3: quality (1-100, default 75)
#   arg4: sampling mode (420, 422, or 444, default 420)
```

### Benchmark

```bash
# Run 30 in-process encodes (excludes CUDA init overhead)
./benchmark input.bmp output.jpg 75 30
```

---

## Project Structure

```
cuda_jpeg_encoder/
├── CMakeLists.txt
├── LICENSE
├── README.md
├── src/
│   ├── main.cu                  # End-to-end encoding pipeline with CUDA Event timers
│   ├── main_benchmark.cu        # 30-run in-process benchmark tool
│   ├── kernels/
│   │   ├── jpeg_encoder.cuh/.cu # RGB->YCbCr, chroma downsample, DCT+Quant+ZZ, DC diff kernels
│   │   └── huffman_gpu.cuh/.cu  # GPU Huffman encode, bit compaction, 0xFF stuffing
│   └── io/
│       ├── bmp_reader.h/.cpp    # 24-bit BMP loader (whole-file + multithreaded)
│       └── jpeg_writer.h/.cpp   # JPEG marker writer (SOF0, DQT, DHT, etc.)
├── tests/
│   ├── test_colorconv.cu        # Validate YCbCr conversion
│   ├── test_dct.cu              # Validate DCT + quantization
│   └── test_huffman.cu          # Validate Huffman bitstream
├── docs/
│   ├── OPTIMIZATION_REPORT.md   # Detailed optimization journey (beginner-friendly)
│   ├── PERFORMANCE_EVALUATION.md # Raw benchmark data across optimization rounds
│   ├── CODE_WALKTHROUGH.md      # Line-by-line code explanation
│   ├── ALGORITHM_EXAMPLES.md    # DCT/Huffman algorithm walkthroughs
│   ├── DEVELOPMENT.md           # Design guidelines and feature roadmap
│   ├── BUILD.md                 # Detailed build instructions
│   ├── TROUBLESHOOTING.md       # Common issues and solutions
│   └── WIKI.md                  # Extended documentation
├── scripts/
│   ├── verify_output.py         # Parse and verify JPEG structure
│   └── verify_jpeg.py           # Reference encoder comparison
└── assets/
    └── images/
        ├── test_1000x1000.bmp
        └── test_1920x1080.bmp
```

---

## Documentation

| Document | Description |
|----------|-------------|
| [docs/OPTIMIZATION_REPORT.md](docs/OPTIMIZATION_REPORT.md) | **Start here.** Complete optimization story from 45.9 ms to 7.5 ms, written for beginners. |
| [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) | Line-by-line explanation of every kernel and function. |
| [docs/PERFORMANCE_EVALUATION.md](docs/PERFORMANCE_EVALUATION.md) | Raw timing tables and bottleneck analysis. |
| [docs/ALGORITHM_EXAMPLES.md](docs/ALGORITHM_EXAMPLES.md) | How DCT, Huffman, and ZigZag work with visual examples. |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Architecture decisions and future feature roadmap. |
| [docs/BUILD.md](docs/BUILD.md) | Platform-specific build instructions. |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Fixing common build and runtime issues. |

---

## Tests

After building, run the unit tests from the build directory:

```bash
./test_colorconv   # GPU vs CPU YCbCr comparison
./test_dct         # DCT on known 8x8 blocks
./test_huffman     # Huffman encode/decode round-trip
```

---

## Architecture Highlights

### Full GPU Bitstream Generation

Unlike most GPU JPEG encoders that leave bitstream compaction and 0xFF stuffing to the CPU, this project performs **both operations on the GPU**:

1. **Bit compaction**: Each thread processes one MCU and writes its variable-length bitstream into a global buffer using `atomicOr`. Because the buffer is zero-initialized, overlapping OR operations from adjacent MCUs merge correctly at bit boundaries.
2. **0xFF stuffing**: A stream compaction pass marks all `0xFF` bytes, computes insertion offsets via `thrust::exclusive_scan`, and writes the final stuffed buffer in parallel.

This eliminates the CPU as a bottleneck and reduces D->H transfer from 32 MB to ~264 KB.

### Parallel DC Differential Encoding

DC prediction is inherently serial. We solve this with a three-phase GPU approach:

1. **Extract**: `extract_dc_*_kernel` gathers DC coefficients into a contiguous array in MCU scan order.
2. **Scan**: `thrust::exclusive_scan` computes prefix sums (parallel).
3. **Writeback**: `write_dc_diff_*_kernel` writes the differences back to the coefficient arrays.

This reduced DC diff time from 29.6 ms to 0.3 ms (99x speedup).

---

## Known Limitations

- Only **Baseline Sequential DCT** mode is supported (no Progressive, no Lossless)
- Input must be **24-bit uncompressed BMP**
- WDDM driver on Windows adds ~90 ms CUDA context initialization overhead (use `benchmark` for accurate timing)

---

## License

[MIT](LICENSE)
