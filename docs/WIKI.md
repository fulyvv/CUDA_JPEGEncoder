# CUDA JPEG Encoder 完整技术 Wiki

> **目标**：通过本文档，你能从零开始理解这个项目的每一行代码、每一个设计决策和每一处数学原理。

---

## 目录

1. [项目介绍](#1-项目介绍)
2. [整体思路与架构决策](#2-整体思路与架构决策)
3. [JPEG Baseline 编码背景](#3-jpeg-baseline-编码背景)
4. [算法设计详解](#4-算法设计详解)
   - 4.1 颜色空间转换 RGB→YCbCr
   - 4.2 4:2:0 色度下采样
   - 4.3 AAN 快速 DCT
   - 4.4 量化与 ZigZag 扫描
   - 4.5 DC 差分编码
   - 4.6 AC 游程编码 (RLE)
   - 4.7 Huffman 变长编码
   - 4.8 比特流拼接与 0xFF 填充
5. [算法流程图](#5-算法流程图)
6. [文件设计思路](#6-文件设计思路)
7. [关键函数解析](#7-关键函数解析)
8. [整体 Pipeline 详解](#8-整体-pipeline-详解)
9. [使用方法](#9-使用方法)
10. [测试思路](#10-测试思路)
11. [测试文件详解](#11-测试文件详解)
12. [关键数学公式汇总](#12-关键数学公式汇总)
13. [最终测试报告](#13-最终测试报告)
14. [调试技巧与踩坑记录](#14-调试技巧与踩坑记录)

---

## 1. 项目介绍

本项目是一个**完整的 Baseline Sequential JPEG 编码器**，输入为 24 位 BGR BMP 图像，输出为标准 `.jpg` 文件。与传统实现（如 libjpeg-turbo）不同，本项目的核心计算步骤全部在 **NVIDIA GPU** 上并行完成，包括：

- 颜色空间转换（RGB→YCbCr）
- 4:2:0 色度下采样
- 8×8 DCT（离散余弦变换）
- 量化与 ZigZag 重排
- Huffman 熵编码

只有文件头写入和比特流最终拼接在 CPU 端完成。

### 为什么写这个项目？

| 学习目标 | 说明 |
|---------|------|
| GPU 并行图像处理 | 理解如何把图像分块、分通道丢给 CUDA Kernel |
| DCT 快速算法 | AAN 算法是图像/视频编解码的核心基础 |
| 数据依赖的 GPU 化 | Huffman 变长编码和 DC 差分都有串行依赖，学习如何在 GPU 上处理它们 |
| JPEG 标准细节 | 亲手实现一遍，比读十遍标准理解更深 |
| 工程化能力 | 从算法到文件格式，理解端到端系统如何串联 |

---

## 2. 整体思路与架构决策

### 2.1 架构总览

```
Host BMP[2048×2048×3]
  → cudaMemcpy To Device
  → GPU: RGB→YCbCr → Y[2048×2048], Cb[2048×2048], Cr[2048×2048]
  → GPU: Downsample Cb/Cr → Cb[1024×1024], Cr[1024×1024]
  → GPU: DCT+Quant+ZigZag → Y_blocks[256×256×64], Cb_blocks[128×128×64], Cr_blocks[128×128×64]
  → GPU: DC Differential Preprocessing (serial kernel)
  → GPU: Huffman Encode (per MCU parallel)
  → Host: Bit-level Compaction + 0xFF Stuffing
  → Host: Write JPEG File (SOI/APP0/DQT/SOF0/DHT/SOS/EOI)
```

### 2.2 关键架构决策

**决策 1：GPU 做 Huffman 编码，CPU 做比特流拼接**

- Huffman 编码本身是**无状态**的（查表即可），适合 GPU 并行。
- 但变长编码后的比特流必须形成一个**跨 MCU 的连续比特流**， MCU 之间可能共享同一个字节的不同位。
- 纯 GPU 拼接需要处理跨 Block 的位偏移竞争，工程复杂度极高（需要原子 OR 或两阶段调度）。
- **折中方案**：GPU 并行生成每个 MCU 的原始比特缓冲，CPU 按比特精度拼接成连续流，最后统一做 0xFF 填充。

**决策 2：DC 差分在 GPU 上做串行预处理**

- DC 系数使用差分编码：`diff[i] = dc[i] - dc[i-1]`。
- 这是扫描顺序上的**串行依赖**。
- 我们在 GPU 上启动一个单线程 Kernel，按 MCU 扫描序遍历所有块，原地计算差分值。
- 之后每个 MCU 的 Huffman 编码就可以独立进行（`last_dc = 0`）。

**决策 3：DCT + Quantization + ZigZag 三合一 Kernel**

- 三个步骤数据局部性极强，合并为单个 Kernel 可减少两次全局内存读写。
- 使用 `__shared__ float s_mem[8×8]` 缓存 8×8 块，DCT 在共享内存内完成。

---

## 3. JPEG Baseline 编码背景

### 3.1 什么是 Baseline Sequential DCT？

JPEG 有多种编码模式，Baseline Sequential DCT 是最常用的一种，特点：

- 基于 8×8 像素块
- 使用有损的 DCT + 量化
- 哈夫曼熵编码（非算术编码）
- 从左到右、从上到下顺序扫描（Sequential）
- 支持 4:2:0 / 4:2:2 / 4:4:4 采样，本项目使用 **4:2:0**

### 3.2 MCU (Minimum Coded Unit)

在 4:2:0 采样下：
- 1 个 MCU = 16×16 像素区域
- 包含 **4 个 Y 8×8 块**（2×2 排列）
- 包含 **1 个 Cb 8×8 块**
- 包含 **1 个 Cr 8×8 块**

对于 2048×2048 的图像：
- MCU 数量 = (2048/16) × (2048/16) = **128 × 128 = 16384 个 MCU**
- Y 块数量 = 256 × 256 = 65536 个
- Cb/Cr 块数量 = 128 × 128 = 16384 个

### 3.3 JPEG 文件结构

```
SOI  (FF D8)          -- Start of Image
APP0 (FF E0)          -- JFIF 标识
DQT  (FF DB) ×2       -- 量化表（亮度+色度）
SOF0 (FF C0)          -- 帧头（尺寸、采样、精度）
DHT  (FF C4) ×4       -- Huffman 表（DC/AC × 亮度/色度）
SOS  (FF DA)          -- 扫描头（组件与 Huffman 表映射）
Entropy Data          -- 熵编码比特流
EOI  (FF D9)          -- End of Image
```

---

## 4. 算法设计详解

### 4.1 颜色空间转换 RGB→YCbCr

**为什么转换？**

人眼对亮度（Y）敏感，对色度（Cb/Cr）不敏感。JPEG 对色度通道可以做更激进的压缩（下采样+粗量化）。

**BT.601 标准公式：**

```
Y  =  0.299·R + 0.587·G + 0.114·B
Cb = -0.168736·R - 0.331264·G + 0.5·B + 128
Cr =  0.5·R - 0.418688·G - 0.081312·B + 128
```

**GPU Kernel 设计：**

```cpp
// Grid: ( (W+15)/16 , (H+15)/16 )
// Block: (16, 16)
// 每个线程处理 1 个像素
__global__ void rgb_to_ycbcr_kernel(...) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    // 读取 BGR（BMP 格式）
    // 计算 Y/Cb/Cr
    // clamp 到 [0, 255]
}
```

- **为什么是 BGR？** BMP 文件按 Blue-Green-Red 顺序存储，不是 RGB。
- **为什么用 `clamp_u8`？** 浮点计算结果可能略微超出 [0, 255]，必须截断。CUDA 的 `fmaxf`/`fminf` 比 `if` 分支更快。

### 4.2 4:2:0 色度下采样

**原理：** 对 Cb/Cr 平面每 2×2 像素取平均，分辨率减半。

```
原 Cb: 2048×2048
下采样后: 1024×1024
```

**GPU Kernel 设计：**

```cpp
// Grid: ( (W/2+15)/16 , (H/2+15)/16 )
// Block: (16, 16)
// 每个线程处理下采样后的 1 个像素（对应原图 2×2 区域）
__global__ void chroma_downsample_kernel(...) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // 0..1023
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // 0..1023
    int src_x = x * 2;
    int src_y = y * 2;
    // 读取 2×2 邻域，求平均
    cb_ds[y*1024+x] = (cb[src_y*2048+src_x] + cb[...]+1] + cb[...+2048] + cb[...+2049]) / 4;
}
```

### 4.3 AAN 快速 DCT

#### 4.3.1 DCT 的作用

离散余弦变换将 8×8 空间域像素块转换为 64 个频率系数：
- **DC 系数 (F[0,0])**：块的平均亮度
- **AC 系数 (其余 63 个)**：不同频率的细节

DCT 的能量集中特性：自然图像的大部分能量集中在低频（左上角），高频系数通常接近 0，便于后续量化压缩。

#### 4.3.2 直接矩阵乘法的复杂度

标准 2D DCT 需要两次 8×8 矩阵乘法（先行变换，再列变换），复杂度为 O(N³) = O(512) 每块，对 65536 个 Y 块来说计算量很大。

#### 4.3.3 AAN 算法原理

Arai/Agui/Nakajima (AAN) 算法通过**蝶形运算**和**常量乘法**将 8 点 1D-DCT 的计算量从 64 次乘法和 56 次加法减少到 **5 次乘法和 29 次加法**。

**核心思想：**
- 利用余弦函数的对称性 `cos(πk/16)` 提取公共因子
- 把标量乘法推迟到列变换后统一做（`C_norm` 归一化）

**AAN 常量（本项目使用）：**

```cpp
#define C_a 1.387039845322148f   // cos(pi/16) * sqrt(2)
#define C_b 1.306562964876377f   // cos(3pi/16) * sqrt(2)
#define C_c 1.175875602419359f   // cos(5pi/16) * sqrt(2)
#define C_d 0.785694958387102f   // cos(7pi/16) * sqrt(2)
#define C_e 0.541196100146197f   // sin(pi/16) * sqrt(2)
#define C_f 0.275899379282943f   // sin(3pi/16) * sqrt(2)
#define C_norm 0.3535533905932737f // 1/sqrt(8)
```

#### 4.3.4 代码解析

```cpp
__device__ void dct_vector(float* v0, int step) {
    // step=1 表示行变换（内存连续）
    // step=8 表示列变换（间隔 8）
    
    // 第一步：蝶形加减
    float X07P = *v0 + *v7;  // x0 + x7
    float X07M = *v0 - *v7;  // x0 - x7
    // ... (x1±x6, x2±x5, x3±x4)
    
    // 第二步：偶部（4点DCT）→ 输出 v0, v2, v4, v6
    *v0 = C_norm * (X07P34PP + X16P25PP);           // F[0]
    *v2 = C_norm * (C_b * X07P34PM + C_e * X16P25PM); // F[2]
    *v4 = C_norm * (X07P34PP - X16P25PP);           // F[4]
    *v6 = C_norm * (C_e * X07P34PM - C_b * X16P25PM); // F[6]
    
    // 第三步：奇部（4点旋转因子）→ 输出 v1, v3, v5, v7
    *v1 = C_norm * (C_a * X07M - C_c * X61M + ...);
    // ...
}
```

**共享内存策略：**

```cpp
__shared__ float s_mem[8 * 8];
// 每个线程加载自己的像素值到 s_mem[ty*8+tx]
__syncthreads();

// 行变换：ty==0 的 8 个线程处理 8 行
if (ty == 0) dct_vector(s_mem + tx * 8, 1);
__syncthreads();

// 列变换：tx==0 的 8 个线程处理 8 列
if (tx == 0) dct_vector(s_mem + ty, 8);
__syncthreads();
```

- **为什么是 `ty==0` 和 `tx==0` 分别做？** 因为 `dct_vector` 会修改 8 个连续或不连续的元素。如果 64 个线程同时调用，每个线程修改 8 个位置，会产生严重的竞争条件和数据覆盖。
- **为什么用共享内存？** 行变换后数据还在共享内存，列变换直接读取，不需要写回全局内存。

### 4.4 量化与 ZigZag 扫描

#### 4.4.1 量化（有损压缩的核心）

```
quantized[i] = round( dct_coeff[i] / quant_table[i] )
```

量化表数值越大，压缩率越高，质量越低。JPEG 标准提供了默认的亮度/色度量化表（经过 50% 质量因子 psychovisual 调优）。

**亮度量化表（自然顺序）：**
```
16  11  10  16  24  40  51  61
12  12  14  19  26  58  60  55
...
```

**注意：** 标准表以自然顺序给出，但 DQT Marker 和 DCT Kernel 内部都需要 **ZigZag 顺序**。因此我们在 Host 端做一次重排：

```cpp
luma_quant_zz[i] = h_luma_quant[h_zigzag[i]];
```

#### 4.4.2 ZigZag 扫描

目的：把二维的 8×8 系数按频率从低到高排列成一维，使得低频在前、高频在后。

```
 0  1  5  6 14 15 27 28
 2  4  7 13 16 26 29 42
 3  8 12 17 25 30 41 43
 ...
```

**GPU 实现：**

```cpp
int zigzag_idx = c_zigzag[ty * 8 + tx];  // 空间位置 → ZigZag 位置
uint8_t q = quant_table[zigzag_idx];
int16_t quant_val = (int16_t)roundf(dct_val / (float)q);
out_zigzag[block_idx * 64 + zigzag_idx] = quant_val;
```

- 每个线程知道自己的 `(tx, ty)`，查表得到 `zigzag_idx`
- 输出直接按 ZigZag 顺序写入全局内存
- 后续 Huffman 编码直接顺序读取 `coeffs[0..63]` 即可

### 4.5 DC 差分编码

#### 4.5.1 为什么差分？

相邻 8×8 块的平均亮度（DC）通常非常接近。直接编码绝对值需要较多比特，但编码**差值** `diff = dc[i] - dc[i-1]` 通常很小，可以用更短的 Huffman 码表示。

#### 4.5.2 Category 与 VLI

JPEG 不直接编码 diff 的二进制，而是将其分为两部分：

1. **Category (范畴)**：表示 diff 需要多少位二进制表示（0~11）
2. **VLI (Variable Length Integer)**：diff 的实际二进制值

| diff 范围 | Category |
|-----------|----------|
| 0 | 0 |
| -1, 1 | 1 |
| -3~-2, 2~3 | 2 |
| -7~-4, 4~7 | 3 |
| ... | ... |
| -1023~-512, 512~1023 | 10 |

**VLI 编码规则：**
- 正数：直接写二进制（如 5 = `101`）
- 负数：写 `value + (2^cat - 1)`（如 -5, cat=3 → `-5 + 7 = 2 = 010`）

**示例：**
- diff = -56
- cat = 6（因为 56 需要 6 位二进制：`111000`）
- VLI = -56 + (2⁶ - 1) = -56 + 63 = 7 = `000111`

#### 4.5.3 GPU 实现

```cpp
__global__ void compute_dc_diffs_kernel_y(int16_t* coeffs, int mcus_x, int mcus_y) {
    int16_t last_dc = 0;
    for (int mcu_y = 0; mcu_y < mcus_y; mcu_y++) {
        for (int mcu_x = 0; mcu_x < mcus_x; mcu_x++) {
            for (int yb = 0; yb < 4; yb++) {  // 每个 MCU 4 个 Y 块
                int bx = mcu_x * 2 + (yb & 1);
                int by = mcu_y * 2 + (yb >> 1);
                int block_idx = by * (mcus_x*2) + bx;
                int16_t dc = coeffs[block_idx * 64];
                coeffs[block_idx * 64] = dc - last_dc;  // 原地写回差分
                last_dc = dc;
            }
        }
    }
}
```

- 单线程串行执行，因为 DC 预测是严格顺序依赖
- 遍历顺序必须**严格等于**后续 Huffman 编码的读取顺序（MCU 行优先，每 MCU 内 2×2 Y 块）

### 4.6 AC 游程编码 (RLE)

#### 4.6.1 基本思想

ZigZag 后高频系数大量为 0。我们不逐个存储，而是记录：

```
(连续零的个数 Run, 非零值的有效位长度 Size) → 查 Huffman AC 表
```

实际编码时写成 `(Run << 4) | Size`，称为 **RS 字节**。

#### 4.6.2 特殊符号

| 符号 | RS 值 | 含义 |
|------|-------|------|
| EOB | 0x00 | Block End（块结束，后续全零） |
| ZRL | 0xF0 | Zero Run Length（16 个连续零） |

**为什么需要 ZRL？** Run 字段只有 4 位，最大表示 15 个零。如果连续零超过 15 个，必须插入 ZRL。

#### 4.6.3 编码流程

```
1. 从后往前找最后一个非零 AC 位置 last_nonzero
2. 从前往后遍历 1..last_nonzero:
   a. 遇到零: zero_run++
      若 zero_run == 16: 输出 ZRL, zero_run = 0
   b. 遇到非零: 输出 (Run, Size) 的 Huffman 码 + VLI
      zero_run = 0
3. 若 last_nonzero < 63: 输出 EOB
```

### 4.7 Huffman 变长编码

#### 4.7.1 标准 Huffman 表

JPEG 标准定义了 4 张表：
- DC Luma (0x00)
- DC Chroma (0x01)
- AC Luma (0x10)
- AC Chroma (0x11)

每张表由两部分组成：
- **BITS[16]**：长度为 `i+1` 的码字有多少个
- **VALS[]**：按码字长度递增排列的符号值

#### 4.7.2 从 BITS/VALS 生成 Huffman 码

算法（Canoncial Huffman Code）：

```
code = 0
count = 0
for len = 1 to 16:
    for j = 1 to BITS[len-1]:
        symbol = VALS[count]
        table[symbol] = {code, len}
        code++
        count++
    code <<= 1   // 左移 1 位，相当于 code *= 2
```

**示例：** DC Luma
- BITS = `{0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0}`
- 长度 2：1 个码字 → symbol 0 得到 `00`
- 长度 3：5 个码字 → symbols 1~5 得到 `010, 011, 100, 101, 110`
- 长度 4：1 个码字 → symbol 6 得到 `1110`
- ...

#### 4.7.3 写入比特流

JPEG 比特流是 **MSB-first（高位在前）**：

```cpp
void write_bits(uint8_t* buf, int& byte_pos, int& bit_pos,
                uint16_t code, uint8_t len) {
    for (int i = len - 1; i >= 0; i--) {  // 从最高位开始
        int bit = (code >> i) & 1;
        buf[byte_pos] |= (bit << (7 - bit_pos));  // OR 到当前字节
        bit_pos++;
        if (bit_pos == 8) { byte_pos++; bit_pos = 0; }
    }
}
```

### 4.8 比特流拼接与 0xFF 填充

#### 4.8.1 为什么需要拼接？

每个 GPU 线程生成一个 MCU 的比特缓冲，但 JPEG 要求所有 MCU 的比特流是**连续的**。一个 MCU 可能结束在某个字节的中间位，下一个 MCU 必须从该位继续。

#### 4.8.2 拼接算法（CPU 端）

```cpp
int global_bit_pos = 0;
for each MCU:
    for each bit in MCU:
        src_byte = bit / 8; src_bit = 7 - (bit % 8);   // 源比特位置
        dst_byte = global_bit_pos / 8;
        dst_bit  = 7 - (global_bit_pos % 8);           // 目标比特位置
        h_bitstream[dst_byte] |= (src_bit << dst_bit);
        global_bit_pos++;
```

复杂度：`O(total_bits)`，约 100 万位，CPU 上瞬间完成。

#### 4.8.3 0xFF 填充 (Byte Stuffing)

JPEG 使用 `0xFF` 作为 Marker 前缀（如 `0xFFD8` = SOI）。如果熵数据中出现裸的 `0xFF` 字节，解码器会误认为是 Marker。因此规定：

> **熵数据中每个 `0xFF` 字节后面必须插入一个 `0x00`**

解码器遇到 `0xFF 0x00` 时，会去掉 `0x00`，只保留 `0xFF` 作为数据。

```cpp
for each byte in bitstream:
    output(byte);
    if (byte == 0xFF) output(0x00);
```

#### 4.8.4 字节对齐

扫描段结束前，如果当前位不在字节边界，需要填充 `1` 直到字节结束：

```cpp
if (global_bit_pos % 8 != 0) {
    remaining = 8 - (global_bit_pos % 8);
    buf[byte] |= (0xFF >> (8 - remaining));
}
```

---

## 5. 算法流程图

### 5.1 端到端数据流

```
┌─────────────────┐
│   BMP File      │
│  (BGR 24-bit)   │
└────────┬────────┘
         │ read_bmp()
         ▼
┌─────────────────┐     cudaMemcpy H→D
│  Host BGR Array │──────────────────────┐
└─────────────────┘                      │
                                         ▼
                              ┌──────────────────────┐
                              │  rgb_to_ycbcr_kernel │
                              │  (GPU: 16×16 blocks) │
                              └──────────┬───────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    ▼                    ▼                    ▼
              ┌─────────┐        ┌─────────────┐       ┌─────────────┐
              │  YPlane │        │   CbPlane   │       │   CrPlane   │
              │2048×2048│        │  2048×2048  │       │  2048×2048  │
              └────┬────┘        └──────┬──────┘       └──────┬──────┘
                   │                    │                     │
                   │                    ▼                     │
                   │           ┌─────────────────┐            │
                   │           │ downsample_kernel│           │
                   │           │   (GPU 4:2:0)    │           │
                   │           └────────┬────────┘            │
                   │                    │                     │
                   │                    ▼                     │
                   │              ┌──────────┐                │
                   │              │ Cb 1024² │                │
                   │              │ Cr 1024² │                │
                   │              └────┬─────┘                │
                   │                   │                      │
                   ▼                   ▼                      ▼
            ┌─────────────────────────────────────────────────────────┐
            │              dct_quant_zigzag_kernel                    │
            │         (GPU: 8×8 blocks, shared mem DCT)              │
            └─────────────────────────────────────────────────────────┘
                                    │
            ┌───────────────────────┼───────────────────────┐
            ▼                       ▼                       ▼
     ┌──────────────┐      ┌──────────────┐       ┌──────────────┐
     │ Y_coeffs     │      │ Cb_coeffs    │       │ Cr_coeffs    │
     │ 65536×64     │      │ 16384×64     │       │ 16384×64     │
     └──────┬───────┘      └──────┬───────┘       └──────┬───────┘
            │                     │                      │
            ▼                     ▼                      ▼
     ┌──────────────────────────────────────────────────────────────┐
     │           compute_dc_diffs_kernel_y / _c                     │
     │              (GPU serial: MCU scan order)                    │
     └──────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
     ┌──────────────────────────────────────────────────────────────┐
     │              huffman_encode_mcu_kernel                       │
     │          (GPU: 1 block per MCU, raw bits output)             │
     └──────────────────────────────────────────────────────────────┘
                                    │
                         cudaMemcpy D→H
                                    ▼
     ┌──────────────────────────────────────────────────────────────┐
     │              CPU Bit-level Compaction                        │
     │         (merge MCU buffers + byte-align + 0xFF stuff)        │
     └──────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
     ┌──────────────────────────────────────────────────────────────┐
     │                   write_jpeg_file()                          │
     │     (SOI/APP0/DQT/SOF0/DHT/SOS/Entropy/EOI)                  │
     └──────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                              output.jpg
```

### 5.2 单 MCU Huffman 编码流程

```
Start MCU
  │
  ├─► Y Block 0 ──► encode_block_device(last_dc=0)
  │                    ├── DC: coeffs[0] → cat + VLI
  │                    └── AC: scan 1..63 → (Run,Size) + VLI → EOB
  │
  ├─► Y Block 1 ──► encode_block_device(last_dc=prev)
  │
  ├─► Y Block 2 ──► encode_block_device(last_dc=prev)
  │
  ├─► Y Block 3 ──► encode_block_device(last_dc=prev)
  │
  ├─► Cb Block  ──► encode_block_device(last_dc=0, chroma tables)
  │
  ├─► Cr Block  ──► encode_block_device(last_dc=0, chroma tables)
  │
  ▼
Write raw bits to global buffer
Record exact bit count
End MCU
```

---

## 6. 文件设计思路

### `src/kernels/jpeg_encoder.cuh`

项目的**核心头文件**，承担三个职责：
1. **CUDA 错误检查宏** `CHECK(call)` — 包装每个 CUDA API 调用
2. **常量定义** — AAN DCT 系数、标准量化表、ZigZag 表
3. **Kernel 声明** — 所有 GPU 函数的接口

设计为 `.cuh`（CUDA Header），因为包含 `__global__` 函数声明，必须被 `.cu` 文件 include。

### `src/kernels/jpeg_encoder.cu`

**核心计算 Kernel 的实现文件**，包含：

| Kernel | 职责 |
|--------|------|
| `rgb_to_ycbcr_kernel` | 颜色空间转换 |
| `chroma_downsample_kernel` | 4:2:0 下采样 |
| `dct_quant_zigzag_kernel` | DCT + 量化 + ZigZag（三合一） |
| `compute_dc_diffs_kernel_y` | Y 通道 DC 差分（MCU 扫描序） |
| `compute_dc_diffs_kernel_c` | Cb/Cr 通道 DC 差分 |

**为什么把 DCT/Quant/ZigZag 合并？**
- 减少全局内存读写次数（从 3 次降为 1 次写入）
- 共享内存 `s_mem[64]` 足够容纳 8×8 float 数组

### `src/kernels/huffman_gpu.cuh / .cu`

**GPU 熵编码模块**。

`huffman_gpu.cuh`：
- 定义 `MAX_MCU_OUTPUT_BYTES` 宏（2048 字节，足够容纳最坏情况的 MCU）
- `HuffmanCode` 结构体（`code: uint16_t`, `length: uint8_t`）
- `init_huffman_tables()` 声明
- Kernel 声明

`huffman_gpu.cu`：
- 存储标准 BITS/VALS 数组（与 JPEG 标准完全一致）
- `build_huffman_table()`：从 BITS/VALS 生成 Canoncial Huffman 码
- `init_huffman_tables()`：Host 端建表 + `cudaMemcpyToSymbol` 到 `__constant__` 内存
- `get_category()` / `get_vli()` / `write_bits()` / `encode_block_device()`：设备端辅助函数
- `huffman_encode_mcu_kernel`：每个 Block 处理一个 MCU
- `compact_mcu_kernel`：预留的 GPU 紧凑 Kernel（当前版本未使用，由 CPU 拼接替代）

**为什么用 `__constant__` 内存存 Huffman 表？**
- 所有线程只读同一张表
- `__constant__` 内存有缓存，比全局内存快得多

### `src/io/bmp_reader.h / .cpp`

**纯 C++ BMP 解析器**，零外部依赖。

设计要点：
- 自定义 `BMP_FILEHEADER` / `BMP_INFOHEADER` 结构体（避免 Windows SDK 的 `wingdi.h` 冲突）
- `#pragma pack(push, 2)` 确保结构体按 2 字节对齐（BMP 文件格式要求）
- 自动处理 BMP 行填充（每行必须是 4 字节倍数）
- 自动处理**行翻转**（BMP 的像素数据通常是 Bottom-up，即最后一行在前）

### `src/io/jpeg_writer.h / .cpp`

**JPEG 文件格式写入器**。

`write_jpeg_file()` 按顺序写入：
1. SOI (`FF D8`)
2. APP0 JFIF (`FF E0` + 16 字节)
3. DQT ×2（亮度表 id=0，色度表 id=1）
4. SOF0（Baseline, 3 组件, Y=0x22, Cb/Cr=0x11）
5. DHT ×4（DC/AC × Luma/Chroma）
6. SOS（扫描头，映射组件到 Huffman 表）
7. 熵数据（传入的 bitstream）
8. EOI (`FF D9`)

所有多字节数值采用 **Big-Endian**（JPEG 标准规定）。

### `src/main.cu`

**Pipeline  Orchestrator**，职责：
1. 读取命令行参数
2. 量化表 ZigZag 重排
3. 读取 BMP
4. GPU 内存分配
5. 依次启动各个 Kernel
6. CPU 比特流拼接
7. 写入文件
8. 释放资源

---

## 7. 关键函数解析

### `rgb_to_ycbcr_kernel`

```cpp
__global__ void rgb_to_ycbcr_kernel(const uint8_t* bgr, uint8_t* y, uint8_t* cb, uint8_t* cr,
                                     int width, int height);
```

- **Grid**: `(ceil(W/16), ceil(H/16))`
- **Block**: `(16, 16)` = 256 线程
- 每个线程计算 1 个像素的 Y/Cb/Cr
- **注意**：BMP 存的是 BGR，所以 `bgr[bgr_idx]` 是 Blue，不是 Red

### `dct_quant_zigzag_kernel`

```cpp
__global__ void dct_quant_zigzag_kernel(const uint8_t* plane, int16_t* out_zigzag,
                                        int width, int height, const uint8_t* quant_table);
```

- **Grid**: `(width/8, height/8)` — 每个 8×8 块一个 Block
- **Block**: `(8, 8)` — 64 线程刚好对应块内 64 像素
- **阶段 1**：每个线程加载自己的像素到 `s_mem[ty*8+tx]`，减 128（level shift）
- **阶段 2**：`ty==0` 的 8 个线程做行 DCT
- **阶段 3**：`tx==0` 的 8 个线程做列 DCT
- **阶段 4**：每个线程量化自己的系数，查 `c_zigzag` 得到输出位置，写入全局内存

### `encode_block_device`

```cpp
__device__ void encode_block_device(const int16_t* coeffs, uint8_t* buf,
                                    int& byte_pos, int& bit_pos,
                                    const HuffmanCode* dc_table,
                                    const HuffmanCode* ac_table, int& last_dc);
```

这是 Huffman 编码的**核心设备函数**，处理一个 8×8 块：

1. **DC 编码**：
   - `dc_diff = coeffs[0] - last_dc`
   - `last_dc = coeffs[0]`（更新预测器）
   - `cat = get_category(dc_diff)`
   - `vli = get_vli(dc_diff, cat)`
   - `write_bits(buf, ..., dc_table[cat].code, dc_table[cat].length)`
   - `write_bits(buf, ..., vli, cat)`

2. **AC 编码**：
   - 从后往前找 `last_nonzero`
   - 遍历 1..last_nonzero：
     - 零计数器满 16 → 写 ZRL (`0xF0`)
     - 非零 → 计算 `(Run, Size)`，写 Huffman 码 + VLI
   - `last_nonzero < 63` → 写 EOB (`0x00`)

### `write_bits`

```cpp
__device__ inline void write_bits(uint8_t* buf, int& byte_pos, int& bit_pos,
                                   uint16_t code, uint8_t len);
```

- 从 `code` 的**最高位**开始逐个写入
- `buf[byte_pos]` 用 `|=` 累积比特，因为初始为 0
- `bit_pos == 8` 时推进 `byte_pos`，重置 `bit_pos = 0`

---

## 8. 整体 Pipeline 详解

`main.cu` 的执行流程可分为 9 个阶段：

| 阶段 | 操作 | 执行位置 |
|------|------|----------|
| 1 | 读取 BMP 文件 | CPU |
| 2 | `cudaMalloc` 分配 GPU 内存 | CPU |
| 3 | `cudaMemcpy` BGR 数据到 Device | CPU→GPU |
| 4 | `rgb_to_ycbcr_kernel` | GPU |
| 5 | `chroma_downsample_kernel` | GPU |
| 6 | `dct_quant_zigzag_kernel` ×3 (Y, Cb, Cr) | GPU |
| 7 | `compute_dc_diffs_kernel_y/_c` | GPU (串行) |
| 8 | `huffman_encode_mcu_kernel` | GPU (并行) |
| 9 | CPU 比特流拼接 + `write_jpeg_file` | CPU |

**阶段 7 为什么用串行 Kernel？**

DC 差分 `diff[i] = dc[i] - dc[i-1]` 是严格的顺序依赖。虽然 Y 通道有 65536 个块，但一个单线程循环只需几微秒（GPU 单线程频率 ~1GHz，65536 次迭代 < 1ms）。

**阶段 8 为什么每个 MCU 只有一个线程工作？**

每个 MCU 内部的 6 个块（4Y+Cb+Cr）之间存在 DC 预测依赖（Y 的 4 个块共享 `last_dc_y`）。如果用一个 Warp（32 线程）处理一个 MCU，需要线程间同步和共享状态传递，反而更复杂。而一个 MCU 的 Huffman 编码计算量很小（通常几百位），单线程足够快。

**阶段 9 的 CPU 拼接算法复杂度：**

- 总比特数约 100~200 万位
- 双重循环：`for each MCU: for each bit: ...`
- 纯位操作，无浮点，CPU 执行时间 < 10ms

---

## 9. 使用方法

### 9.1 直接编译（单命令）

```bash
# Windows + NVCC
nvcc -O2 -std=c++17 -Xcompiler "/Zc:preprocessor" -I src \
  -o jpeg_encoder.exe \
  src/main.cu src/kernels/jpeg_encoder.cu src/kernels/huffman_gpu.cu \
  src/io/bmp_reader.cpp src/io/jpeg_writer.cpp

# 运行
./jpeg_encoder.exe path/to/input.bmp path/to/output.jpg [quality] [sampling_mode]

# 示例
./jpeg_encoder.exe ../bgr8.bmp output.jpg         # 默认 quality=75, 4:2:0
./jpeg_encoder.exe ../bgr8.bmp output.jpg 85      # quality=85, 4:2:0
./jpeg_encoder.exe ../bgr8.bmp output.jpg 75 422  # quality=75, 4:2:2
./jpeg_encoder.exe ../bgr8.bmp output.jpg 95 444  # quality=95, 4:4:4
```

**参数说明：**

| 位置 | 参数 | 范围/可选值 | 默认值 |
|------|------|------------|--------|
| 1 | `input.bmp` | 24 位 BGR BMP 文件路径 | 必填 |
| 2 | `output.jpg` | 输出 JPEG 文件路径 | 必填 |
| 3 | `quality` | 1 ~ 100 | 75 |
| 4 | `sampling_mode` | `420` / `422` / `444` | `420` |

**质量因子（quality）**：数值越大，量化步长越小，图像质量越高，文件越大。质量 50 对应标准 JPEG 默认量化表。

**采样模式**：
- `420`：色度 2x2 平均下采样，文件最小，默认
- `422`：色度水平方向 2:1 下采样，文件中等
- `444`：无色度下采样，文件最大，细节最丰富

### 9.2 CMake 构建（推荐）

```bash
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=86  # 根据你的 GPU 调整
cmake --build . --config Release

# 运行
./Release/jpeg_encoder.exe ../bgr8.bmp output.jpg 75 420
```

### 9.3 运行测试

```bash
# 颜色转换测试
./test_colorconv.exe

# DCT 测试
./test_dct.exe

# Huffman 编码测试
./test_huffman.exe
```

---

## 10. 测试思路

### 10.1 单元测试设计原则

| 测试 | 目标 | 验证方法 |
|------|------|----------|
| `test_colorconv` | 颜色转换正确性 | GPU 结果 vs CPU 双精度参考值 |
| `test_dct` | DCT 正交性与量化精度 | 均匀块输入 → 期望固定 DC、全零 AC |
| `test_huffman` | Huffman 码流比特级正确 | 单 MCU 已知系数 → 手工计算期望比特流 |

### 10.2 集成测试设计

| 维度 | 方法 |
|------|------|
| 图像质量 | Python PIL 解码输出 JPG，与原始 BMP 对比 PSNR/MSE |
| 文件格式 | `verify_output.py` 解析 Marker，确认结构合规 |
| 性能 | `time` 命令或 CUDA Events 测量端到端耗时 |

---

## 11. 测试文件详解

### `tests/test_colorconv.cu`

```cpp
// 1. 读取 BMP
// 2. 拷贝到 GPU，启动 rgb_to_ycbcr_kernel
// 3. 拷贝回 Host，计算 Y/Cb/Cr 均值
// 4. CPU 端用相同公式（double 精度）计算参考均值
// 5. 对比输出
```

**为什么允许微小差异？** GPU 使用 `float` 单精度并逐像素 `clamp` 到 `uint8_t`，CPU 用 `double` 累加后再平均。差异通常在 0.5 以内。

### `tests/test_dct.cu`

```cpp
// 输入：64 个值为 16 的像素（Y=16）
// 经过 level shift: 16 - 128 = -112
// 2D DCT 后，DC = -112 * 8 = -896（因为 2D DCT 的 DC 是求和）
// 量化：round(-896 / 16) = -56
// AC 全为 0（因为均匀块没有频率变化）
```

**预期输出：**
```
-56   0   0   0   0   0   0   0
  0   0   0   0   0   0   0   0
... (全零)
```

### `tests/test_huffman.cu`

```cpp
// 构造 1 个 MCU：
//   4 个 Y 块：DC=-56，AC 全零
//   Cb 块：DC=0，AC 全零
//   Cr 块：DC=0，AC 全零
//
// 手工计算期望：
//   每个 Y 块：DC cat6(4b) + VLI(-56)=000111(6b) + EOB=1010(4b) = 14b
//   Cb/Cr 各：DC cat0(2b) + EOB=00(2b) = 4b
//   总计：4×14 + 4 + 4 = 64 bits = 8 bytes
```

**验证方式**：程序输出比特流，与手工按位推导的 `E1 EB 87 AE 1E B8 7A 00` 对比。

---

## 12. 关键数学公式汇总

### 12.1 YCbCr 颜色转换

```
| Y  |   | 0.299    0.587    0.114   |   | R |   |  0  |
| Cb | = | -0.168736 -0.331264 0.5    | · | G | + | 128 |
| Cr |   | 0.5     -0.418688 -0.081312|   | B |   | 128 |
```

### 12.2 2D DCT（标准定义）

```
          2     7   7              (2x+1)uπ      (2y+1)vπ
F(u,v) = --- · Σ   Σ  f(x,y) · cos(--------) · cos(--------)
          N    x=0 y=0              2N            2N

其中 N=8, C(u),C(v) = 1/sqrt(2) for u,v=0 else 1
```

### 12.3 AAN 快速 DCT 等价性

AAN 通过代数变换把 DCT 矩阵分解为：

```
F = C_norm · T_even · f + C_norm · T_odd · f
```

其中 `T_even` 和 `T_odd` 只含加减和少量常数乘法，计算量从 O(N³) 降到 O(N² log N)。

### 12.4 量化

```
F_quant(u,v) = round( F(u,v) / Q(u,v) )
```

### 12.5 DC 差分

```
diff[0] = dc[0]
diff[i] = dc[i] - dc[i-1]   (i > 0)
```

### 12.6 Category 计算

```
cat(val) = floor(log2(|val|)) + 1    (val ≠ 0)
cat(0) = 0
```

### 12.7 VLI 编码

```
VLI(val, cat) = val                        (val ≥ 0)
VLI(val, cat) = val + 2^cat - 1            (val < 0)
```

### 12.8 PSNR（峰值信噪比）

```
MSE  = (1/(H·W·3)) · Σ (R_orig - R_jpg)² + (G_orig - G_jpg)² + (B_orig - B_jpg)²

         255²
PSNR = 10 · log10(------)
         MSE
```

- PSNR > 40 dB：人眼几乎无法区分
- PSNR 30~40 dB：优秀
- PSNR 25~30 dB：可接受
- PSNR < 25 dB：明显失真

---

## 13. 最终测试报告

### 13.1 单元测试结果

| 测试项 | 状态 | 说明 |
|--------|------|------|
| `test_colorconv` | ✅ 通过 | GPU/CPU YCbCr 均值差 < 1.0 |
| `test_dct` | ✅ 通过 | DC=-56，AC 全零，与理论一致 |
| `test_huffman` | ✅ 通过 | 输出 64 bits，手工验算完全匹配 |

### 13.2 集成测试结果

| 指标 | 数值 |
|------|------|
| 输入图像 | 2048×2048 BGR BMP |
| 输出文件 | output.jpg |
| 文件大小 | ~136 KB |
| **PSNR** | **35.45 dB** |
| MSE | 18.54 |
| 最大像素误差 (R/G/B) | 82 / 59 / 88 |
| 平均像素误差 (R/G/B) | 2.91 / 2.21 / 3.65 |
| 99 分位误差 | 14 / 11 / 19 |

### 13.3 性能基准

| 指标 | 数值 |
|------|------|
| 端到端耗时 | ~0.22 s |
| 熵编码数据量 | 1,094,051 bits (~133.6 KB) |
| 0xFF 填充后 | 138,934 bytes |
| 测试环境 | Windows 11, CUDA 12.x, NVCC + MSVC 14.44 |

### 13.4 文件格式验证

`verify_output.py` 输出：
```
Segments found: 9 (APP0, DQT×2, SOF0, DHT×4, SOS)
SOI present: YES
EOI present: YES
DQT count: 2 (expected 2)
DHT count: 4 (expected 4)
Invalid 0xFF sequences: 0
PASS
```

---

## 14. 调试技巧与踩坑记录

### Bug 1：PSNR 仅 ~6 dB（图像完全损坏）

**现象**：输出 JPG 能打开，但内容是一片混乱的色块。

**根因**：量化表顺序错误。`h_luma_quant` 以自然顺序存储，但 DCT Kernel 的 `quant_table[zigzag_idx]` 期望 ZigZag 顺序。导致低频系数用了高频的量化值（如 DC 用了 99），高频系数用了低频的量化值（如 AC 用了 16）。

**修复**：
```cpp
for (int i = 0; i < 64; i++) {
    luma_quant_zz[i] = h_luma_quant[h_zigzag[i]];
}
```

### Bug 2：PSNR 修复后仍仅 ~17 dB（块边界亮度突变）

**现象**：图像大致可见，但每个 16×16 MCU 边界有明显的亮度跳变。

**根因**：DC 差分按**行主序**计算（0,1,2,3...），但 Huffman 编码按 **MCU 扫描序** 读取（0,1,2W,2W+1,2,3...）。两者的块顺序不一致，导致解码器的 DC 累积完全错误。

**修复**：`compute_dc_diffs_kernel_y` 必须严格按 MCU 扫描顺序遍历块：
```cpp
for (mcu_y)
  for (mcu_x)
    for (yb = 0..3)  // MCU 内 2x2 Y 块
```

### Bug 3：比特流拼接导致解码错位

**现象**：熵解码中途失败或图像后半部分花屏。

**根因**：原方案对每个 MCU 做字节对齐（末尾补 1），然后用 GPU `compact_mcu_kernel` 按字节拼接。这导致 MCU 之间插入了填充位，解码器将其误读为下一个 MCU 的 Huffman 码。

**修复**：改为 CPU 按**比特精度**拼接，仅在整张图像末尾做一次字节对齐和 0xFF 填充。

### 调试 checklist

| 问题 | 检查点 |
|------|--------|
| 图像全黑/全白 | 检查 DCT level shift 是否为 -128 |
| 颜色偏移 | 检查 BMP 读取是否处理了 BGR→RGB 翻转 |
| 块效应严重 | 检查量化表顺序是否为 ZigZag |
| 亮度突变 | 检查 DC diff 遍历顺序是否与 Huffman 扫描序一致 |
| 解码器报错 | 检查 0xFF 填充是否在全局比特流完成后统一做 |
| 文件打不开 | 检查 SOI/EOI 是否完整，Big-Endian 是否正确 |

---

## 附录：推荐阅读

1. **ITU-T T.81** — JPEG 标准原文（最权威）
2. **Arai, Agui, Nakajima** — "A Fast DCT-SQ Scheme for Images" (1988)
3. **libjpeg-turbo 源码** — 对比 CPU 优化实现
4. **NVIDIA nvJPEG 文档** — 了解工业级 GPU JPEG 实现

---

*本文档对应项目版本：cuda_jpeg_encoder ( reorganized )*
