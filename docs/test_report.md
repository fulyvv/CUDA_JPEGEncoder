# CUDA JPEG Encoder 测试报告

## 1. 测试环境

| 项目 | 版本/配置 |
|------|-----------|
| 操作系统 | Windows 11 Home China |
| CUDA Toolkit | 12.x |
| NVCC | 支持 C++17 |
| C++ 编译器 | Microsoft Visual Studio BuildTools 2022 (MSVC 14.44) |
| GPU | NVIDIA (支持 CUDA 的计算卡) |
| Python | 3.14.3（用于图像验证）|
| 测试图像 | `bgr8.bmp` (2048x2048, 24-bit BGR) |

## 2. 单元测试

### 2.1 颜色空间转换 (`test_colorconv.exe`)

**目的**: 验证 GPU `rgb_to_ycbcr_kernel` 输出与 CPU 参考实现一致。

**结果**:
```
GPU Y/Cb/Cr mean: 57.14, 122.36, 130.17
CPU Y/Cb/Cr mean: 57.61, 122.83, 130.63
```

**判定**: 通过。差异来源于 GPU 逐像素 `uint8_t` 截断与 CPU 双精度浮点均值计算的区别，属于预期行为。

### 2.2 DCT + 量化 (`test_dct.exe`)

**目的**: 验证均匀 8x8 块（所有像素值 = 16）经过 DCT+量化+ZigZag 后输出正确。

**结果**:
```
DCT+Quant output (zigzag order):
 -56    0    0    0    0    0    0    0
   0    0    0    0    0    0    0    0
   ... (剩余全为 0)
Expected DC: -56, AC[1..63]: 0
```

**判定**: 通过。DC = `round((16 - 128) * 8 / 16) = -56`，所有 AC 为 0，与理论值一致。

### 2.3 Huffman 编码 (`test_huffman.exe`)

**目的**: 验证单 MCU（4 个 uniform Y 块 + Cb + Cr）的 GPU Huffman 编码输出比特流与手工计算一致。

**结果**:
```
MCU output size: 64 bits (8 bytes)
Bytes: E1 EB 87 AE 1E B8 7A 00
```

**手工验算**:
- 每 Y 块: DC cat6(4b) + VLI(-56,6)=000111(6b) + EOB=1010(4b) = 14b
- 4 Y 块: 56b
- Cb/Cr 各: DC cat0=00(2b) + EOB=00(2b) = 4b
- 总计: 64b = 8 字节
- 比特流拼接结果与程序输出 `E1 EB 87 AE 1E B8 7A 00` 完全一致

**判定**: 通过。

## 3. 集成测试

### 3.1 端到端编码

**命令**:
```bash
jpeg_encoder.exe ../bgr8.bmp output.jpg
```

**输出**:
```
Input: 2048x2048 BMP
Total entropy coded bits: 1094051 (133.6 KB)
Total entropy coded size: 138934 bytes
Output written to: output.jpg
```

### 3.2 图像质量评估

使用 Python PIL + NumPy 对比原始 BMP 与输出 JPEG：

| 指标 | 数值 |
|------|------|
| MSE | 18.54 |
| PSNR | **35.45 dB** |
| 最大绝对误差 (R/G/B) | 82 / 59 / 88 |
| 平均绝对误差 (R/G/B) | 2.91 / 2.21 / 3.65 |
| 99 百分位误差 (R/G/B) | 14 / 11 / 19 |

**判定**: 通过。PSNR 35.45 dB 属于标准 JPEG 默认量化表下的典型水平，视觉上无显著失真。

### 3.3 文件格式验证

运行 `verify_output.py` 检查 JPEG 结构：

```
File: output.jpg
Total size: 139559 bytes
Segments found: 9
  APP0, DQT(x2), SOF0, DHT(x4), SOS
Verification:
  SOI present: YES
  EOI present: YES
  DQT count: 2 (expected 2)
  DHT count: 4 (expected 4)
  Image dimensions: 2048x2048
  Invalid 0xFF sequences: 0
PASS
```

**判定**: 通过。所有必需标记（SOI/APP0/DQT/SOF0/DHT/SOS/EOI）完整，无非法 0xFF 序列。

### 3.4 性能基准

| 项目 | 数值 |
|------|------|
| 输入尺寸 | 2048 x 2048 |
| 输出文件大小 | ~136 KB |
| 端到端耗时 | ~0.22 秒 |
| 备注 | 包含文件 IO、CUDA 上下文初始化、Host-Device 数据传输 |

## 4. 问题与修复记录

| 问题 | 根因 | 修复方案 |
|------|------|----------|
| 初始 PSNR 仅 ~5.8 dB | 量化表顺序不匹配（自然顺序 vs ZigZag 顺序） | Host 端预处理 `luma_quant_zz[i] = h_luma_quant[h_zigzag[i]]` |
| PSNR 仍仅 ~17 dB | DC 差分按行主序计算，但 Huffman 按 MCU 扫描序读取，导致预测状态错位 | 修改 `compute_dc_diffs_kernel_y/_c` 严格按 MCU 扫描序计算差分 |
| 比特流拼接错误 | 原 GPU compact 按字节拼接，导致 MCU 间填充位被解码器误读 | CPU 端按比特精度拼接，统一做字节对齐与 0xFF 填充 |

## 5. 结论

所有单元测试与集成测试均通过。编码器能够正确将 2048x2048 BMP 图像编码为标准 Baseline JPEG，输出图像质量（PSNR ~35.5 dB）符合预期，文件结构符合 JPEG 标准。
