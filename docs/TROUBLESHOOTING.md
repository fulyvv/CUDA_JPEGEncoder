# 调试与排错手册

> 本文档汇总了开发 CUDA JPEG Encoder 过程中遇到的真实 bug，以及对应的排查思路和修复方法。当你修改代码后输出异常时，按图索骥即可定位问题。

---

## 目录

1. [调试哲学](#1-调试哲学)
2. [快速诊断流程图](#2-快速诊断流程图)
3. [已知的致命陷阱](#3-已知的致命陷阱)
4. [按症状排查](#4-按症状排查)
5. [使用工具缩小范围](#5-使用工具缩小范围)
6. [高级调试技巧](#6-高级调试技巧)

---

## 1. 调试哲学

GPU + CPU 混合程序的 bug 有一个特点：**同一个错误症状，根因可能完全不同**。

例如"图像有条纹"：
- 可能是 ZigZag 表顺序写反了
- 可能是 DC 差分遍历顺序错了
- 可能是量化表用了 natural order 而非 zigzag order

因此排错的核心是**缩小范围**：先确定错误发生在 GPU 阶段还是 CPU 阶段，再确定是哪一个具体步骤。

**黄金法则**：
1. 永远先跑单元测试（`test_*.exe`），确认基础模块是否完好
2. 用 `verify_output.py` 检查 JPEG 文件结构是否合法
3. 如果文件结构合法但图像内容错，用二分法注释掉部分 pipeline 步骤

---

## 2. 快速诊断流程图

```
编码完成，输出 output.jpg
        │
        ▼
┌─────────────────────────────┐
│  文件能正常打开吗？          │
└─────────────────────────────┘
    │                 │
   否                是
    │                 ▼
    │        ┌─────────────────────────────┐
    │        │  图像内容是否正确？          │
    │        └─────────────────────────────┘
    │            │                 │
    │           否                是
    │            │                 │
    ▼            ▼                 ▼
┌────────┐  ┌──────────────┐   完成！
│文件结构 │  │ 颜色/纹理    │
│错误    │  │ / 块状错误   │
└────┬───┘  └──────┬───────┘
     │             │
     ▼             ▼
┌────────────┐  ┌──────────────────┐
│1. 检查是否 │  │1. 先确认是颜色问题 │
│  写入 EOI  │  │  还是纹理问题      │
│2. 检查 DHT │  │2. 颜色问题 → 第4.1节│
│  表是否完整│  │3. 纹理问题 → 第4.2节│
│3. 检查熵数据│  └──────────────────┘
│  是否截断  │
└────────────┘
```

---

## 3. 已知的致命陷阱

以下三个 bug 是本项目开发过程中**最难排查**的，它们都会导致图像损坏，但症状各不相同。如果你修改了相关代码，首先检查这几个点。

### 陷阱 1：量化表顺序不匹配（PSNR ≈ 5~8 dB）

**现象**：JPEG 能正常解码打开，但图像质量极差，方块效应极其严重，像打了马赛克。

**根因**：JPEG 标准规定 DQT（Define Quantization Table）marker 中的量化表必须按 **ZigZag 顺序**存储。但 `h_luma_quant[64]` 和 `h_chroma_quant[64]` 在代码中是按 **自然顺序**（行优先）定义的。如果 DCT kernel 直接用 `h_zigzag[i]` 去索引自然序列表，而 `write_jpeg_file()` 又错误地传入了自然序列表，两者就会"碰巧对齐"；但如果只改了一边，就会出现频带错位——低频系数用了高频的量化步长，高频系数用了低频的步长。

**具体表现**：
- 低频分量被大量杀死 → 图像失去渐变，变成大块纯色
- 高频分量被过度保留 → 块内出现噪声

**排查方法**：
```cpp
// 在 main.cu 中检查这两处是否使用了同一个变量：

// 1. 传给 GPU DCT kernel 的量化表
cudaMemcpyToSymbol(d_luma_quant, luma_quant_zz, 64);

// 2. 传给 JPEG writer 的量化表
write_jpeg_file(..., luma_quant_zz, chroma_quant_zz, ...);

// 两处必须完全一致！
```

**修复**：在 `main.cu` 中统一生成 zigzag 序列表：
```cpp
uint8_t luma_quant_zz[64];
for (int i = 0; i < 64; i++) {
    luma_quant_zz[i] = h_luma_quant[h_zigzag[i]];
}
```

---

### 陷阱 2：DC 差分扫描顺序错误（PSNR ≈ 15~20 dB）

**现象**：图像整体轮廓和颜色大致正确，但出现**有规律的水平条纹或重影**，尤其是渐变区域。

**根因**：Baseline JPEG 要求 DC 系数做差分预测：`DC_n = DC_raw_n - DC_raw_{n-1}`，其中 `n-1` 是**编码顺序**中的前一个块，而非空间位置上的左邻块。

在本项目中，编码顺序由 `huffman_encode_mcu_kernel` 中的循环决定：
```cpp
// MCU 扫描顺序（以 4:2:0 为例）：
// MCU(0,0): Y[0,0], Y[1,0], Y[0,1], Y[1,1], Cb[0,0], Cr[0,0]
// MCU(1,0): Y[2,0], Y[3,0], Y[2,1], Y[3,1], Cb[1,0], Cr[1,0]
// ...
```

如果 `compute_dc_diffs_kernel` 简单地按 row-major 顺序遍历 block（0,1,2,3,4,5...），那么 MCU(0,0) 的第三个 Y 块（空间上在第二行第一列）的 "前一个块" 会被错误地认为是空间上的左邻块（第二行第零列），而不是 MCU(0,0) 的第二个 Y 块。

**排查方法**：检查 `compute_dc_diffs_kernel_y` 的循环结构。必须是三层循环：
```cpp
for (int mcu_y = 0; mcu_y < mcus_y; mcu_y++) {
    for (int mcu_x = 0; mcu_x < mcus_x; mcu_x++) {
        for (int yb = 0; yb < 4; yb++) {
            int bx = mcu_x * 2 + (yb & 1);   // 0,1,0,1
            int by = mcu_y * 2 + (yb >> 1);  // 0,0,1,1
            // ... 差分计算
        }
    }
}
```

如果 `bx`/`by` 的计算是 `bx = block_idx % blocks_x`，就是错的。

**修复**：参考 `jpeg_encoder.cu` 中的 `compute_dc_diffs_kernel_y` 和 `compute_dc_diffs_kernel_c`。

---

### 陷阱 3：Bitstream 拼接破坏比特连续性（无法解码或完全错乱）

**现象**：JPEG 文件结构完整（`verify_output.py` 通过），但图片查看器报错"图片已损坏"，或者解码出完全无意义的彩色噪声。

**根因**：Huffman 编码是**变长编码**，两个相邻 MCU 的比特流在边界处不一定是字节对齐的。例如 MCU 0 输出 43 个比特，MCU 1 输出 37 个比特，拼接时 MCU 1 的第 1 个比特要紧接着 MCU 0 的第 43 个比特，中间不能有任何填充。

早期实现中，每个 MCU 的 Huffman kernel 在本地缓冲区中先按**字节对齐**输出，并在每个 MCU 内部做 0xFF 填充。然后 CPU/GPU 把这些字节缓冲区直接拼接。这导致：
- 每个 MCU 末尾多了 `0~7` 个填充比特
- 这些填充比特被解码器误认为是下一个 Huffman 码字
- 解析立即出错，且错误会传播到后续所有 MCU

**排查方法**：
1. 计算所有 `mcu_sizes[i]` 的总和（以比特为单位）
2. 对比最终写入 JPEG 的熵数据长度（以比特为单位）
3. 如果熵数据长度是字节对齐的（总比特数 % 8 == 0），但单个 MCU 的比特数大多不是 8 的倍数，就说明有问题

**修复**：
1. Huffman kernel 只记录**原始比特**，不做字节对齐，也不做 0xFF 填充
2. `mcu_sizes[i]` 记录每个 MCU 的**精确比特数**
3. CPU 端按**比特级**拼接所有 MCU（逐位拷贝）
4. 拼接完成后，对整个连续比特流做一次全局的字节对齐和 0xFF 填充

---

## 4. 按症状排查

### 4.1 颜色相关问题

#### 症状：图像能打开，但整体偏色（如天空变绿、人脸发紫）

**可能原因 A：RGB→YCbCr 系数错误**

JPEG 标准使用 BT.601 系数：
```
Y  = 0.299 * R + 0.587 * G + 0.114 * B
Cb = -0.1687 * R - 0.3313 * G + 0.5 * B + 128
Cr = 0.5 * R - 0.419 * G - 0.081 * B + 128
```

如果系数写错（如把 0.299 和 0.114 互换），Y 通道会混入过多蓝色信息，Cb/Cr 通道会失衡。

**排查**：运行 `tests/test_colorconv.exe`，对比 GPU 输出与 CPU 双精度参考实现。如果测试失败，检查 `rgb_to_ycbcr_kernel` 中的浮点系数。

**可能原因 B：BMP 通道顺序与 Kernel 期望不一致**

BMP 文件存储的是 **BGR**（Blue, Green, Red），但颜色转换公式期望的是 **RGB**（Red, Green, Blue）。如果 kernel 直接按 `bgr[idx] = R, bgr[idx+1] = G, bgr[idx+2] = B` 读取，R 和 B 就会互换。

**排查**：检查 `rgb_to_ycbcr_kernel` 的读取顺序：
```cpp
// 正确：BMP 是 BGR
float b = d_bgr[bgr_idx];      // Blue
float g = d_bgr[bgr_idx + 1];  // Green
float r = d_bgr[bgr_idx + 2];  // Red

// 然后代入公式：
// Y = 0.299f * r + 0.587f * g + 0.114f * b
```

如果 `r` 和 `b` 的读取位置互换，图像就会偏色。

**可能原因 C：Cb/Cr 平面在下采样时写反了**

如果 `chroma_downsample_kernel` 中 Cb 和 Cr 的输出数组互换，解码器会把 Cb 当 Cr、Cr 当 Cb 来解码，导致互补色偏移。

---

#### 症状：图像整体偏暗或偏亮

**可能原因 A：量化表整体过大**

如果量化表被错误地乘了一个大于 1 的系数（如把 quality factor 的 scale 公式写反了），所有 DCT 系数会被过度量化，高频和低频都被杀死，图像失去细节且偏暗。

**可能原因 B：DCT 归一化系数错误**

AAN DCT 中的 `C_norm = 1.0f / sqrtf(8.0f)` 用于最终归一化。如果漏乘或多乘了这个系数，DC 分量会整体缩放，导致图像偏亮或偏暗。

---

### 4.2 纹理/块状相关问题

#### 症状：严重的方块效应（8×8 像素块边界清晰可见）

**可能原因 A：量化表顺序错误**（见陷阱 1）

**可能原因 B：DCT 没有正确执行**

如果 DCT kernel 中 `__syncthreads()` 位置错误，行变换和列变换之间没有正确同步，会导致数据竞争，DCT 输出完全错误。

**排查**：运行 `tests/test_dct.exe`。如果失败，检查 `dct_quant_zigzag_kernel` 中的同步点：
```cpp
// 行 DCT 完成后必须同步
__syncthreads();

// 列 DCT 完成后必须同步
__syncthreads();
```

**可能原因 C：ZigZag 表错误**

如果 `h_zigzag[64]` 的值不正确，量化后的系数会被写到错误的位置。例如 `(Run,Size)` 本来应该是 `(0,3)`，但因为 ZigZag 错位变成了 `(2,1)`，Huffman 码字和 VLI 都会变错。

**排查**：打印 `h_zigzag` 并与标准 JPEG ZigZag 表对比：
```cpp
// 标准 ZigZag（前 16 个索引）：
// 0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42
```

---

#### 症状：图像有规律的条纹（水平或垂直）

**可能原因 A：DC 差分顺序错误**（见陷阱 2）

**可能原因 B：Cb/Cr 下采样时边界处理错误**

如果下采样 kernel 在读取 2×2 块时索引计算错误（如宽度没有除以 2），会导致色度平面的周期性错位，在图像上表现为彩色条纹。

**排查**：检查 `chroma_downsample_kernel` 中的坐标计算：
```cpp
// 正确：读取 2x2 块
int src_x = dst_x * 2;
int src_y = dst_y * 2;
float c = (d_in[(src_y) * width + src_x] +
           d_in[(src_y) * width + src_x + 1] +
           d_in[(src_y + 1) * width + src_x] +
           d_in[(src_y + 1) * width + src_x + 1]) * 0.25f;
```

如果 `src_x`/`src_y` 的计算漏掉了 `* 2`，就会读取错误的像素。

---

#### 症状：图像整体形状对，但细节区域全是噪声

**可能原因：AC 系数的 Huffman 编码错误**

如果 AC 的 `(Run/Size)` 对应的 Huffman 表查询错误，或者 VLI（Variable Length Integer）编码错误，解码器会解析出错误的零游程和非零值。

**排查**：运行 `tests/test_huffman.exe`。这个测试构造了一个已知系数的 MCU，并验证输出的比特流是否与手算结果一致。如果测试失败，检查：
1. `get_category()` 对负数的处理是否正确（VLI 对负数是原码的按位取反）
2. `encode_block_device()` 中 ZRL 和 EOB 的条件是否正确
3. DC/AC 的 Huffman 表是否用反了（亮度和色度有不同的表）

---

### 4.3 文件结构相关问题

#### 症状：输出文件打不开，提示"格式不支持"

**可能原因 A：缺少 SOI 或 EOI**

JPEG 文件必须以 `FF D8`（SOI）开头，以 `FF D9`（EOI）结尾。如果 `write_jpeg_file()` 中漏写了这两个 marker，任何解析器都会拒绝。

**排查**：用十六进制编辑器打开文件，检查前两个字节和后两个字节。

**可能原因 B：某个 marker 的长度字段错误**

JPEG 中可变长度的 marker（如 DQT、DHT、SOF0）后面紧跟着一个 16 位大端长度字段（包含长度本身）。如果这个长度算错了，解析器会在错误的位置寻找下一个 marker，导致找不到 `FF` 前缀。

**排查**：运行 `python scripts/verify_output.py output.jpg`，它会检查所有 marker 的位置和长度。

**可能原因 C：DHT 表不完整或格式错误**

DHT marker 包含 BITS（16 字节）和 VALS（可变长度）。如果 BITS 数组的和（即码字数）与 VALS 的实际长度不匹配，解析器会混淆 Huffman 码字和图像数据。

**排查**：确认 `build_huffman_table()` 生成的表与标准表一致。可以用已知正确的 JPEG 文件的 DHT 段做对比。

---

#### 症状：图片查看器能打开，但显示"图片已截断"

**可能原因：熵数据中的 0xFF 填充错误**

JPEG 规定熵数据中的任何 `0xFF` 字节后面必须跟一个 `0x00`（stuffing byte），以防止被误认为是 marker。如果这个规则被破坏：
- 如果漏插 `0x00`：`FF` 后面恰好是某个 marker 的 ID（如 `D9`），解析器会提前认为文件结束
- 如果多插了 `0x00`：解码器会把 `0x00` 当作图像数据，导致比特偏移

**排查**：用十六进制编辑器搜索所有的 `FF` 字节，确认：
- `FF D8`、`FF D9`、`FF DB` 等 marker 是否合法
- `FF` 后面是否总是跟着 `00`（熵数据内）或另一个 marker ID（段边界）

---

## 5. 使用工具缩小范围

### 5.1 单元测试

| 测试程序 | 验证内容 | 如果失败说明什么 |
|---------|---------|----------------|
| `test_colorconv.exe` | GPU YCbCr vs CPU 参考 | 颜色转换 kernel 错误 |
| `test_dct.exe` | Uniform 块 DCT 输出 | DCT 算法或量化错误 |
| `test_huffman.exe` | 已知 MCU 的比特流 | Huffman 编码逻辑错误 |

**使用方法**：
```bash
# 逐个运行，确认基础模块正常
cd build
./tests/test_colorconv.exe
./tests/test_dct.exe
./tests/test_huffman.exe
```

如果某个测试失败，问题就被缩小到了对应的模块。

### 5.2 Python 验证脚本

```bash
python scripts/verify_output.py output.jpg
```

这个脚本检查：
- 文件是否以 `FF D8` 开头、以 `FF D9` 结尾
- 必需的 marker（SOI, DQT, SOF0, DHT, SOS, EOI）是否都存在且顺序正确
- DQT 段长度是否合理
- DHT 段数量是否为 4

**如果脚本报告 PASS 但图像内容错**，说明问题不在文件格式，而在编码逻辑（颜色转换、DCT、Huffman 等）。

### 5.3 用 Python PIL 做像素级对比

```python
from PIL import Image
import numpy as np

# 读取原始 BMP
bmp = Image.open("bgr8.bmp").convert("RGB")
# 读取编码后的 JPEG
jpg = Image.open("output.jpg").convert("RGB")

# 计算差异
diff = np.abs(np.array(bmp) - np.array(jpg))
print(f"Max difference: {diff.max()}")
print(f"Mean difference: {diff.mean():.2f}")

# 找出差异最大的区域
max_idx = np.unravel_index(np.argmax(diff), diff.shape)
print(f"Max at: {max_idx}")
```

如果最大差异出现在某个固定周期（如每 8 行或每 16 行），说明是块级别的处理错误（DCT 或 Huffman）。

---

## 6. 高级调试技巧

### 6.1 Dump GPU 中间结果到文件

在 `main.cu` 的每个 GPU 步骤后添加 `cudaMemcpy` 和文件写入，把中间结果保存为文本文件：

```cpp
// 示例：Dump DCT 后的 Y 系数（前 10 个块）
std::vector<int16_t> h_y_zigzag(y_blocks * 64);
cudaMemcpy(h_y_zigzag.data(), d_y_zigzag, y_blocks * 64 * sizeof(int16_t), cudaMemcpyDeviceToHost);

FILE* f = fopen("dump_y_zigzag.txt", "w");
for (int b = 0; b < 10; b++) {
    fprintf(f, "Block %d:\n", b);
    for (int i = 0; i < 64; i++) {
        fprintf(f, "%4d ", h_y_zigzag[b * 64 + i]);
        if ((i + 1) % 8 == 0) fprintf(f, "\n");
    }
    fprintf(f, "\n");
}
fclose(f);
```

通过查看 dump 文件，可以确认：
- 颜色转换后的 Y/Cb/Cr 值是否在合理范围（0~255）
- DCT 后的 DC 值是否约为原始像素平均值的 8 倍
- 量化后是否大部分 AC 系数变为 0

### 6.2 对比已知正确的比特流

`test_huffman.exe` 中使用了一个人工构造的 MCU，其期望比特流是硬编码的。你可以构造自己的测试用例：

1. 手工设计一个 8×8 块的量化后系数（如 `[12, 3, -1, 0, ... 0]`）
2. 手工计算期望的 Huffman 比特流
3. 在 `test_huffman.cu` 中添加新的测试用例

手工计算步骤：
1. DC = 12，假设前一个 DC = 5，差值 = 7
2. DC Category = 3（因为 7 在 [4,7] 区间），查 DC 亮度表 → 码字 `100` (3 bits)
3. VLI(7) = `111` (3 bits，因为 7 的二进制是 111)
4. DC 总输出：`100111` (6 bits)
5. AC：第一个 AC = 3，前面 0 个零 → (0,3)
6. 查 AC 亮度表 (0,3) → 码字 `100` (3 bits)
7. VLI(3) = `11` (2 bits)
8. 下一个 AC = -1，前面 0 个零 → (0,1)
9. 查 AC 亮度表 (0,1) → 码字 `00` (2 bits)
10. VLI(-1) = `0` (1 bit，-1 的 VLI 是 0)
11. 后面全是 0 → EOB = `1010` (4 bits)
12. 总比特流：`100 111 100 11 00 0 1010` = `100111100110001010`

### 6.3 使用十六进制编辑器查看 Marker

推荐工具：HxD (Windows)、xxd/hexdump (Linux)

一个合法 JPEG 的前几个字节应该是：
```
Offset  0  1  2  3  4  5  6  7   8  9  A  B  C  D  E  F
0000   FF D8 FF E0 00 10 4A 46  49 46 00 01 01 00 00 01   ......JFIF......
0010   00 01 00 00 FF DB 00 43  00 10 0B 0C 0E 0C 0A 10   ......C.........
```

用编辑器检查：
- `FF D8` 在 offset 0
- `FF E0` (APP0) 在 offset 2
- `FF DB` (DQT) 在 offset 14（因为 APP0 长度是 0x0010 = 16，14+2+16=32，注意包含长度自身）

### 6.4 分段注释法

如果不确定错误发生在 GPU 阶段还是 CPU 阶段，可以临时修改 `main.cu`，跳过某些步骤：

```cpp
// 调试技巧：跳过 Huffman，直接写入全零熵数据
// 如果这样输出的是灰色图像（DC=0），说明文件格式正确
// 如果还是打不开，说明文件格式有问题
```

或者把 GPU 输出替换为已知值：
```cpp
// 调试技巧：让所有 DCT 系数为 0，除了 DC
// 这样 Huffman 编码只输出 EOB，容易验证 bitstream 拼接是否正确
__global__ void debug_fill_zero(...) {
    int idx = ...;
    if (idx % 64 == 0) {
        out[idx] = 0;  // DC = 0
    } else {
        out[idx] = 0;  // AC = 0
    }
}
```

---

## 附录：常见错误码速查

| 错误现象 | 最可能原因 | 首先检查 |
|---------|-----------|---------|
| PSNR < 10 dB | 量化表顺序错误 | `luma_quant_zz` 是否统一 |
| PSNR 15~25 dB | DC 差分顺序错误 | `compute_dc_diffs_kernel` 循环 |
| 图像偏色 | RGB/BGR 混淆 | `rgb_to_ycbcr_kernel` 读取顺序 |
| 全黑图像 | DC 差分溢出或 EOI 缺失 | DC diff 值范围、`write_jpeg_file` 结尾 |
| 块边界明显 | DCT 错误或量化太狠 | `test_dct.exe`、量化表值 |
| 水平彩色条纹 | Cb/Cr 下采样索引错 | `chroma_downsample_kernel` |
| 打不开文件 | Marker 缺失或长度错 | `verify_output.py` |
| 某行后错乱 | 0xFF 填充错误 | 熵数据中 `FF` 后面是否跟 `00` |
| 解码器报错 "invalid Huffman code" | Huffman 表损坏 | `build_huffman_table()` 输出 |
