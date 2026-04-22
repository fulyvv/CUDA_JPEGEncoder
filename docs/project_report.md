# CUDA JPEG Encoder 项目报告

## 1. 项目概述

本项目实现了一个完整的 **Baseline Sequential JPEG 编码器**，输入为 24 位 BGR BMP 图像，输出为标准 JPEG 文件。核心计算步骤（颜色空间转换、色度下采样、DCT、量化、ZigZag、Huffman 熵编码）均在 GPU 上并行完成，CPU 负责比特流拼接与文件格式封装。

## 2. 系统架构

### 2.1 数据流

```
BMP (Host BGR) 
  -> cudaMemcpy To Device
  -> GPU: RGB -> YCbCr
  -> GPU: 4:2:0 Chroma Downsampling
  -> GPU: DCT + Quantization + ZigZag
  -> GPU: DC Differential Preprocessing (serial per component)
  -> GPU: Huffman Encode (per MCU)
  -> Host: Bit-level Compaction + 0xFF Stuffing
  -> Host: JPEG File Header + Entropy Data + EOI
```

### 2.2 MCU 结构

采用标准 JPEG YUV420 采样：
- 每个 MCU = 16x16 像素
- 4 个 Y 8x8 块（2x2 排列）
- 1 个 Cb 8x8 块
- 1 个 Cr 8x8 块

### 2.3 文件结构

```
cuda_jpeg_encoder/
├── main.cu              # 端到端 Pipeline
├── jpeg_encoder.cuh     # 常量定义、核函数声明
├── jpeg_encoder.cu      # GPU 核函数实现
│   ├── rgb_to_ycbcr_kernel
│   ├── chroma_downsample_kernel
│   ├── dct_quant_zigzag_kernel
│   └── compute_dc_diffs_kernel_y / _c
├── huffman_gpu.cuh      # Huffman 相关常量与声明
├── huffman_gpu.cu       # GPU Huffman 编码实现
│   └── huffman_encode_mcu_kernel
├── bmp_reader.h/.cpp    # 纯 C++ BMP 读取器（无 OpenCV）
├── jpeg_writer.h/.cpp   # CPU 端 JPEG 文件头写入
├── test_colorconv.cu    # 颜色转换单元测试
├── test_dct.cu          # DCT+量化单元测试
├── test_huffman.cu      # Huffman 编码单元测试
└── verify_output.py     # JPEG 结构验证脚本
```

## 3. 关键技术实现

### 3.1 AAN 快速 DCT

采用 Arai/Agui/Nakajima (AAN) 快速 8x8 DCT 算法，通过共享内存减少全局内存访问。行列变换分两步执行，每步仅由 8 个线程完成，避免 warp 内竞争。

### 3.2 DCT + Quantization + ZigZag 合并

将三个步骤合并为单个 CUDA Kernel，减少中间数据在全局内存的读写：
- Grid: `(width/8, height/8)`
- Block: `(8, 8)`
- Shared Memory: `8x8 float`
- 输出: `int16_t` 系数，按 ZigZag 顺序排列

### 3.3 GPU Huffman 编码

每个 CUDA Block 处理一个 MCU，单线程串行完成该 MCU 内 6 个块的变长编码：
- DC 系数直接使用预处理后的差分值
- AC 系数进行 Run-Length 编码（支持 ZRL 与 EOB）
- 使用 `__constant__` 内存存储标准 JPEG Huffman 表
- 输出原始比特缓冲区与精确比特数（不在 GPU 端做字节对齐或 0xFF 填充）

### 3.4 CPU 比特流拼接

由于 JPEG 熵编码段是一个跨 MCU 的连续比特流，任意位置的字节边界都可能被相邻 MCU 共享，纯 GPU 拼接需要处理跨 Block 的位偏移竞争。实现上选择：
- GPU 生成每个 MCU 的原始比特缓冲
- CPU 按比特精度拼接为连续比特流
- CPU 统一做字节对齐（填充 1）和 0xFF 填充

该方案避免了复杂的 GPU 原子操作，同时保留了 Huffman 编码的并行性。

### 3.5 DC 差分预处理

DC 预测是扫描顺序上的串行依赖。为实现 GPU 并行编码，在 Huffman 前加入串行 Kernel：
- 按 MCU 扫描顺序（左到右、上到下）遍历块
- 计算 `diff[i] = dc[i] - dc[i-1]`（首块 diff = dc[0]）
- 原地写回差分值

Y 分量按每 MCU 内 4 块顺序处理，Cb/Cr 每 MCU 1 块。

## 4. 设计决策与折中

| 决策 | 说明 |
|------|------|
| GPU Huffman + CPU 拼接 | Huffman 变长编码的比特流拼接存在跨 MCU 位偏移依赖，纯 GPU 实现工程复杂度极高。保留 GPU 并行编码，CPU 负责串行拼接，兼顾效率与正确性。 |
| 不使用 Restart Marker | 虽然可以在每个 MCU 后插入 Restart Marker 以允许字节对齐，但会增加文件体积且非典型用法。选择连续比特流方案。 |
| 量化表 ZigZag 重排 | `h_luma_quant` 等以自然顺序存储，而 DCT Kernel 与 JPEG DQT Marker 均要求 ZigZag 顺序。在 Host 端做一次重排后分别传给 Device 和文件写入器。 |
| 去除 OpenCV 依赖 | BMP 读取器使用纯 C++ 标准库实现，降低外部依赖。 |

## 5. 已知限制

- 输入图像尺寸必须是 **16 的倍数**（未实现边界填充）
- 仅支持 **Baseline Sequential DCT** 模式
- 未实现质量因子（Quality Factor）调整，使用标准量化表
- 未实现 4:2:2 或 4:4:4 采样模式

## 6. 性能指标（参考）

- 输入: 2048x2048 BGR BMP
- 输出: ~136 KB JPEG
- 端到端耗时: ~0.22 秒（含文件 IO 与 CUDA 上下文初始化）
- 输出 PSNR: ~35.5 dB（标准量化表下典型值）
