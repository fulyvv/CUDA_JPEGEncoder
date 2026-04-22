# 源码逐行导读（Code Walkthrough）

> 本文档的目标是：带着你一行一行读源码，告诉你每一行代码在做什么、为什么这么写、不写会怎样。

---

## 目录

1. [阅读指南](#1-阅读指南)
2. [jpeg_encoder.cuh — 项目的"宪法"](#2-jpeg_encodercuh--项目的宪法)
3. [jpeg_encoder.cu — GPU 计算核心](#3-jpeg_encodercu--gpu-计算核心)
4. [huffman_gpu.cuh / .cu — 熵编码引擎](#4-huffman_gpush--cu--熵编码引擎)
5. [bmp_reader.h / .cpp — BMP 解析器](#5-bmp_readerh--cpp--bmp-解析器)
6. [jpeg_writer.h / .cpp — JPEG 文件组装器](#6-jpeg_writerh--cpp--jpeg-文件组装器)
7. [main.cu — 总指挥](#7-maincu--总指挥)
8. [测试文件解析](#8-测试文件解析)

---

## 1. 阅读指南

### 1.1 建议的阅读顺序

不要从上到下按文件顺序读，按**数据流**顺序读：

```
main.cu (先看整体框架)
  → bmp_reader.h/cpp (输入怎么进来的)
  → jpeg_encoder.cuh (常量定义)
  → jpeg_encoder.cu (GPU 核心计算)
  → huffman_gpu.cuh/cpp (熵编码)
  → jpeg_writer.h/cpp (输出怎么出去的)
  → 回到 main.cu (理解 Pipeline 串联)
```

### 1.2 你需要的前置知识

- C++ 基础（类、指针、引用）
- CUDA 基础（`__global__`, `__device__`, `__shared__`, block/grid 概念）
- JPEG 基础（如果不懂，先读 `WIKI.md` 第 3~4 章）

---

## 2. `jpeg_encoder.cuh` — 项目的"宪法"

这个文件被**几乎所有** `.cu` 文件 include，它定义了：
1. CUDA 错误检查宏
2. AAN DCT 数学常数
3. 标准 JPEG 量化表
4. ZigZag 扫描表
5. Kernel 函数声明

### 2.1 CHECK 宏

```cpp
#define CHECK(call)                                                            \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            printf("CUDA Error %s:%d %s\n", __FILE__, __LINE__,                \
                   cudaGetErrorString(err));                                   \
            exit(1);                                                           \
        }                                                                      \
    } while (0)
```

- **`do { ... } while (0)`**：这是 C 宏的经典技巧，确保宏在任何上下文（如 `if` 语句）中都能正确展开。
- **为什么用 `exit(1)` 而不是抛异常？** CUDA 代码常在混合 C/C++ 环境中使用，`exit` 最简单可靠。
- **如果不写这个宏？** 每次 CUDA 调用后手动检查返回值，代码量翻倍，而且容易漏掉。

### 2.2 AAN 常数

```cpp
#define C_a 1.387039845322148f
#define C_b 1.306562964876377f
...
#define C_norm 0.3535533905932737f
```

- 这些值是 `sqrt(2) * cos(kπ/16)` 或 `sqrt(2) * sin(kπ/16)` 的预计算结果。
- **为什么是 `#define` 而不是 `const float`？** 在 CUDA 早期版本中，`#define` 更确保编译器内联。现代 CUDA 中 `constexpr` 也可以，但 `#define` 兼容性最好。

### 2.3 量化表

```cpp
static const uint8_t h_luma_quant[64] = { 16, 11, 10, 16, ... };
```

- `static const` 表示这是**编译期常量**，存放在可执行文件的只读数据段。
- **为什么是自然顺序？** 标准文档就是这样给的。我们在 `main.cu` 里用 `h_zigzag` 把它重排成 ZigZag 顺序。

### 2.4 ZigZag 表

```cpp
static const uint8_t h_zigzag[64] = {
    0,  1,  5,  6,  14, 15, 27, 28,
    2,  4,  7,  13, 16, 26, 29, 42,
    ...
};
```

- `h_zigzag[i]` 的含义：**自然顺序索引 `i` 的元素，在 ZigZag 顺序中的位置是什么。**
- 例如自然索引 2（第 0 行第 2 列）→ ZigZag 位置 5。
- 在 `main.cu` 中：`luma_quant_zz[i] = h_luma_quant[h_zigzag[i]];`
  - 意思是：ZigZag 位置 `i` 上的量化值 = 自然位置 `h_zigzag[i]` 上的量化值。

### 2.5 Kernel 声明

```cpp
__global__ void rgb_to_ycbcr_kernel(...);
__global__ void chroma_downsample_kernel(...);
__global__ void dct_quant_zigzag_kernel(...);
__global__ void compute_dc_diffs_kernel_y(...);
__global__ void compute_dc_diffs_kernel_c(...);
```

- 只在 `.cuh` 中声明，在 `.cu` 中实现。这是 C/C++ 的标准分离编译模式。
- 注意 `compute_dc_diffs_kernel_y` 和 `_c` 是两个独立函数，因为 Y 和 Cb/Cr 的块遍历逻辑不同。

---

## 3. `jpeg_encoder.cu` — GPU 计算核心

### 3.1 `c_zigzag[]`

```cpp
__constant__ uint8_t c_zigzag[64] = { ... };
```

- **`__constant__`**：存放在 GPU 的常量内存区，带缓存，所有线程只读。
- 内容与 `h_zigzag` 完全相同，复制一份到 GPU 是为了让 Kernel 能访问。
- **为什么不能直接用 `h_zigzag`？** `h_zigzag` 是 Host 端的 `static const`，GPU 设备代码看不到 Host 内存中的符号（除非用 `cudaMemcpyToSymbol`）。

### 3.2 `clamp_u8`

```cpp
__device__ inline uint8_t clamp_u8(float v) {
    v = fmaxf(0.0f, fminf(255.0f, v));
    return (uint8_t)v;
}
```

- **`__device__`**：只能在 GPU 设备端调用。
- **`inline`**：建议编译器内联展开，减少函数调用开销。
- **`fmaxf` / `fminf`**：CUDA 内置的单精度浮点 max/min，比用 `if` 分支更快（因为 GPU 是 SIMT 架构，分支会 diverge）。
- **为什么先 `fminf` 再 `fmaxf`？** `fminf(255, v)` 把上限截到 255，然后 `fmaxf(0, ...)` 把下限截到 0。等价于 `clamp(v, 0, 255)`。

### 3.3 `rgb_to_ycbcr_kernel`

```cpp
__global__ void rgb_to_ycbcr_kernel(const uint8_t* bgr, uint8_t* y, uint8_t* cb, uint8_t* cr,
                                     int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y_idx >= height) return;
```

- **变量命名**：用 `y_idx` 而不是 `y`，避免和输出指针 `y` 冲突。
- **边界检查**：`if (x >= width || y_idx >= height) return;`
  - 因为 Grid 尺寸是 `ceil(W/16)` 和 `ceil(H/16)`，当 W/H 不是 16 倍数时，右下角会多出一些线程。这些线程必须提前返回，否则越界读写。
  - **如果不写这个检查？** 程序会越界访问内存，大概率崩溃或产生错误结果。

```cpp
    int idx = y_idx * width + x;
    int bgr_idx = idx * 3;
    uint8_t B = bgr[bgr_idx];
    uint8_t G = bgr[bgr_idx + 1];
    uint8_t R = bgr[bgr_idx + 2];
```

- **BMP 的像素布局**：`BGRBGRBGR...`，所以 `bgr_idx = idx * 3`。
- 注意是 **B、G、R** 顺序，不是 R、G、B。如果顺序错了，颜色会偏。

```cpp
    y[idx]  = clamp_u8(0.299f * R + 0.587f * G + 0.114f * B);
    cb[idx] = clamp_u8(-0.168736f * R - 0.331264f * G + 0.5f * B + 128.0f);
    cr[idx] = clamp_u8(0.5f * R - 0.418688f * G - 0.081312f * B + 128.0f);
}
```

- 系数来自 **ITU-R BT.601** 标准，这是 JPEG 标准规定的转换矩阵。
- 所有系数都是 `float` 类型（带 `f` 后缀），确保单精度计算。
- `+ 128.0f`：Cb/Cr 的零点是 128（无符号 8 位范围是 0~255）。

### 3.4 `chroma_downsample_kernel`

```cpp
__global__ void chroma_downsample_kernel(const uint8_t* cb_full, const uint8_t* cr_full,
                                          uint8_t* cb_ds, uint8_t* cr_ds,
                                          int full_w, int full_h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int half_w = full_w / 2;
    int half_h = full_h / 2;
    if (x >= half_w || y >= half_h) return;
```

- 输入分辨率是 `full_w × full_h`（如 2048×2048），输出是 `half_w × half_h`（1024×1024）。
- Grid 按输出分辨率配置：`((half_w+15)/16, (half_h+15)/16)`。

```cpp
    int src_x = x * 2;
    int src_y = y * 2;
    int src_idx = src_y * full_w + src_x;
    int dst_idx = y * half_w + x;

    cb_ds[dst_idx] = (cb_full[src_idx] + cb_full[src_idx + 1] +
                      cb_full[src_idx + full_w] + cb_full[src_idx + full_w + 1]) / 4;
```

- 每个输出像素对应输入的 2×2 邻域：
  ```
  (src_x, src_y)       (src_x+1, src_y)
  (src_x, src_y+1)     (src_x+1, src_y+1)
  ```
- 索引计算：
  - 同行右邻：`+1`
  - 下一行左邻：`+full_w`
  - 下一行右邻：`+full_w + 1`
- **整数除法 `/4`**：因为四个 `uint8_t` 求和最大 1020，不会溢出 `int`（自动类型提升），再除以 4 得到 0~255。

### 3.5 `dct_vector`（AAN 核心）

这是整个项目**数学最密集**的函数。

```cpp
__device__ void dct_vector(float* v0, int step) {
    float* v1 = v0 + step;
    float* v2 = v1 + step;
    ...
    float* v7 = v6 + step;
```

- `v0` 指向 8 个 float 数组的首元素。
- `step` 表示相邻元素的内存间隔：
  - `step=1`：行变换，元素连续（如 `s_mem[row*8 + col]`）
  - `step=8`：列变换，元素间隔 8（如 `s_mem[row + col*8]`）
- 用指针而不是数组索引，是为了同一套代码兼容行/列两种布局。

```cpp
    float X07P = *v0 + *v7;   // x0 + x7
    float X16P = *v1 + *v6;   // x1 + x6
    float X25P = *v2 + *v5;   // x2 + x5
    float X34P = *v3 + *v4;   // x3 + x4

    float X07M = *v0 - *v7;   // x0 - x7
    float X61M = *v6 - *v1;   // x6 - x1  (注意顺序！)
    float X25M = *v2 - *v5;   // x2 - x5
    float X43M = *v4 - *v3;   // x4 - x3  (注意顺序！)
```

- 前两步是**蝶形运算**（Butterfly）：把 8 个输入通过加减组合成 8 个中间值。
- 注意 `X61M = *v6 - *v1` 和 `X43M = *v4 - *v3`，不是 `v1-v6`。这是因为 DCT 的奇部公式需要特定的符号。

```cpp
    float X07P34PP = X07P + X34P;   // (x0+x7) + (x3+x4)
    float X07P34PM = X07P - X34P;   // (x0+x7) - (x3+x4)
    float X16P25PP = X16P + X25P;   // (x1+x6) + (x2+x5)
    float X16P25PM = X16P - X25P;   // (x1+x6) - (x2+x5)
```

- 这一步是**偶部的进一步分解**：8 点 DCT 的偶部等价于一个 4 点 DCT。

```cpp
    *v0 = C_norm * (X07P34PP + X16P25PP);
    *v2 = C_norm * (C_b * X07P34PM + C_e * X16P25PM);
    *v4 = C_norm * (X07P34PP - X16P25PP);
    *v6 = C_norm * (C_e * X07P34PM - C_b * X16P25PM);
```

- `v0, v2, v4, v6` 是**偶数频率输出**（F[0], F[2], F[4], F[6]）。
- `C_norm = 1/sqrt(8)`：2D DCT 需要在行、列变换后各乘一次归一化因子。AAN 算法把它们合并到这一步。

```cpp
    *v1 = C_norm * (C_a * X07M - C_c * X61M + C_d * X25M - C_f * X43M);
    *v3 = C_norm * (C_c * X07M + C_f * X61M - C_a * X25M + C_d * X43M);
    *v5 = C_norm * (C_d * X07M + C_a * X61M + C_f * X25M - C_c * X43M);
    *v7 = C_norm * (C_f * X07M + C_d * X61M + C_c * X25M + C_a * X43M);
}
```

- `v1, v3, v5, v7` 是**奇数频率输出**（F[1], F[3], F[5], F[7]）。
- 每个输出都是四个中间值的线性组合，系数就是 AAN 常数。

### 3.6 `dct_quant_zigzag_kernel`

```cpp
__global__ void dct_quant_zigzag_kernel(const uint8_t* plane, int16_t* out_zigzag,
                                        int width, int height, const uint8_t* quant_table) {
    cg::thread_block cta = cg::this_thread_block();
    __shared__ float s_mem[8 * 8];
```

- **`cooperative_groups`**：用于显式同步线程块内的所有线程。
- **`__shared__ float s_mem[64]`**：每个 Block 独占一块共享内存，生命周期与该 Block 相同。

```cpp
    int block_x = blockIdx.x;
    int block_y = blockIdx.y;
    int tx = threadIdx.x;  // 0-7
    int ty = threadIdx.y;  // 0-7

    int px = block_x * 8 + tx;
    int py = block_y * 8 + ty;
```

- 每个 CUDA Block 处理图像中的一个 8×8 像素块。
- `block_x/y` 是块坐标，`tx/ty` 是块内线程坐标。
- `px/py` 是全局像素坐标。

```cpp
    float val = 0.0f;
    if (px < width && py < height) {
        val = (float)plane[py * width + px] - 128.0f;
    }
    s_mem[ty * 8 + tx] = val;
    cg::sync(cta);
```

- **Level Shift**：JPEG 标准要求 DCT 前减去 128，使像素值以 0 为中心（范围 [-128, 127]）。这能让 DCT 的 DC 系数更小，提高压缩率。
- **边界保护**：`if (px < width && py < height)` — 虽然本项目只处理 16 倍数尺寸，但保留这个检查是好习惯。
- **`cg::sync(cta)`**：所有 64 个线程必须都写完共享内存后，才能开始 DCT。

```cpp
    if (ty == 0) {
        float* row_ptr = s_mem + tx * 8;
        dct_vector(row_ptr, 1);
    }
    cg::sync(cta);
```

- **行 DCT**：只有 `ty == 0` 的 8 个线程（即每个 Warp 中的前 8 个线程）执行。
- `row_ptr = s_mem + tx * 8`：第 `tx` 行的起始地址。
- 执行完后必须 `sync`，因为列 DCT 要读取行 DCT 的结果。

```cpp
    if (tx == 0) {
        float* col_ptr = s_mem + ty;
        dct_vector(col_ptr, 8);
    }
    cg::sync(cta);
```

- **列 DCT**：`tx == 0` 的 8 个线程（每列一个线程）执行。
- `col_ptr = s_mem + ty`：第 `ty` 列的起始地址，步长 8。

**为什么不能所有线程同时做 DCT？**

如果 64 个线程都调用 `dct_vector(row_ptr, 1)`：
- 线程 (0,0) 修改 `s_mem[0..7]`（第 0 行）
- 线程 (0,1) 修改 `s_mem[8..15]`（第 1 行）
- ...
- 看起来不冲突？但实际上 `dct_vector` 内部通过指针修改了 8 个元素，而每个线程的 `row_ptr` 不同，确实不冲突。
- **但是**，如果 64 个线程同时做行 DCT，每个 Warp（32 线程）内会有 4 个线程做行 DCT，28 个线程空转（`if` 分支 diverge）。这在现代 GPU 上是可以接受的。
- 实际上我们限制为 8 个线程是为了**代码清晰**和避免潜在的 bank conflict。在本项目中，两种方式的性能差异极小。

```cpp
    float dct_val = s_mem[ty * 8 + tx];
    int zigzag_idx = c_zigzag[ty * 8 + tx];
    uint8_t q = quant_table[zigzag_idx];
    int16_t quant_val = (int16_t)roundf(dct_val / (float)q);
```

- `dct_val`：经过行列 DCT 后的浮点系数。
- `zigzag_idx`：当前 `(tx, ty)` 位置对应的 ZigZag 索引。
- `quant_table[zigzag_idx]`：ZigZag 位置上的量化值。
- `roundf`：四舍五入到最近的整数。注意 CUDA 的 `roundf` 向远离零的方向舍入到最近的偶数？不，`roundf` 就是数学上的四舍五入（半值向上）。

```cpp
    int block_idx = block_y * (width / 8) + block_x;
    out_zigzag[block_idx * 64 + zigzag_idx] = quant_val;
}
```

- `block_idx`：当前 8×8 块在图像中的线性索引（行优先）。
- 输出布局：`[num_blocks][64]`，每个块的 64 个系数按 ZigZag 顺序存储。
- 不同线程写不同的 `zigzag_idx`，所以**没有写冲突**。

### 3.7 `compute_dc_diffs_kernel_y`

```cpp
__global__ void compute_dc_diffs_kernel_y(int16_t* coeffs, int mcus_x, int mcus_y) {
    int16_t last_dc = 0;
    int y_blocks_x = mcus_x * 2;
    for (int mcu_y = 0; mcu_y < mcus_y; mcu_y++) {
        for (int mcu_x = 0; mcu_x < mcus_x; mcu_x++) {
            for (int yb = 0; yb < 4; yb++) {
                int bx = mcu_x * 2 + (yb & 1);   // yb=0,1 → bx=0,1; yb=2,3 → bx=0,1
                int by = mcu_y * 2 + (yb >> 1);   // yb=0,1 → by=0;   yb=2,3 → by=1
                int block_idx = by * y_blocks_x + bx;
                int16_t dc = coeffs[block_idx * 64];
                coeffs[block_idx * 64] = dc - last_dc;
                last_dc = dc;
            }
        }
    }
}
```

- 这是**单线程串行 Kernel**。`last_dc` 是线程局部变量，按 MCU 扫描序推进。
- `yb & 1`：`yb % 2`，得到 MCU 内 x 偏移（0 或 1）。
- `yb >> 1`：`yb / 2`，得到 MCU 内 y 偏移（0 或 1）。
- 遍历顺序：**MCU 行优先**，MCU 内按 Y0→Y1→Y2→Y3。

**为什么这个顺序必须与 Huffman 编码的读取顺序完全一致？**

因为解码器也会按这个顺序累积 DC：`decoded[i] = decoded[i-1] + diff[i]`。如果编码时的 `diff[i]` 不是按正确顺序计算的，解码器就会累积错误值。

---

## 4. `huffman_gpu.cuh` / `.cu` — 熵编码引擎

### 4.1 `MAX_MCU_OUTPUT_BYTES`

```cpp
#define MAX_MCU_OUTPUT_BYTES 2048
```

- 每个 MCU 的输出缓冲区上限。
- 最坏情况估算：6 个块 × 64 系数 × (16 bits Huffman + 16 bits VLI) = 12288 bits ≈ 1536 bytes。
- 2048 字节足够覆盖最坏情况 + 0xFF 填充冗余。

### 4.2 `build_huffman_table`

```cpp
static void build_huffman_table(const uint8_t* bits, const uint8_t* vals,
                                 HuffmanCode* table, int table_size) {
    for (int i = 0; i < table_size; i++) {
        table[i].code = 0;
        table[i].length = 0;
    }

    int count = 0;
    uint16_t code = 0;
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < bits[i]; j++) {
            uint8_t val = vals[count];
            table[val].code = code;
            table[val].length = i + 1;
            code++;
            count++;
        }
        code <<= 1;
    }
}
```

这是 **Canonical Huffman Code** 的生成算法：

1. `bits[i]` 表示长度为 `i+1` 的码字有多少个。
2. 同一长度的码字是连续递增的（如 00, 01, 100, 101...）。
3. 长度增加时，`code <<= 1`（左移 1 位，相当于在末尾补 0）。

**示例：** DC Luma
- `bits = {0,1,5,1,1,1,1,1,1,0...}`
- i=0 (len=1): bits[0]=0, code=0
- i=1 (len=2): bits[1]=1, code=0 → val=0 得到 `00`, code=1
- `code <<= 1` → code=2 (二进制 `10`)
- i=2 (len=3): bits[2]=5, code 从 2 开始递增 → vals 1~5 得到 `010, 011, 100, 101, 110`
- `code <<= 1` → code=14 (二进制 `1110`)
- i=3 (len=4): bits[3]=1, val=6 得到 `1110`

### 4.3 `get_category`

```cpp
__device__ inline int get_category(int16_t val) {
    if (val == 0) return 0;
    int v = val < 0 ? -val : val;
    int cat = 0;
    while (v > 0) {
        v >>= 1;
        cat++;
    }
    return cat;
}
```

- 计算 `val` 的二进制位数（不含符号位）。
- `cat(0)=0`, `cat(1)=1`, `cat(-1)=1`, `cat(2..3)=2`, `cat(4..7)=3`, ...
- **为什么是右移而不是 `log2`？** GPU 上整数位操作比浮点 `log2` 快得多。

### 4.4 `get_vli`

```cpp
__device__ inline uint16_t get_vli(int16_t val, int cat) {
    if (val >= 0) return val;
    return (1 << cat) + val - 1;
}
```

- 正数：直接返回。
- 负数：`val + (2^cat - 1)`。
- 示例：`val=-56, cat=6` → `64 + (-56) - 1 = 7` → 二进制 `000111`。

### 4.5 `write_bits`

```cpp
__device__ inline void write_bits(uint8_t* buf, int& byte_pos, int& bit_pos,
                                   uint16_t code, uint8_t len) {
    for (int i = len - 1; i >= 0; i--) {
        int bit = (code >> i) & 1;
        buf[byte_pos] |= (bit << (7 - bit_pos));
        bit_pos++;
        if (bit_pos == 8) {
            byte_pos++;
            bit_pos = 0;
        }
    }
}
```

- `i` 从 `len-1` 递减到 0：从**最高位**开始写入。
- `buf[byte_pos] |= ...`：使用 `|=` 而不是 `=`，因为当前字节可能已有之前写入的位。
- `7 - bit_pos`：MSB 对应 bit 7，LSB 对应 bit 0。
- `bit_pos == 8` 时推进到下一个字节，并重置 `bit_pos`。

### 4.6 `encode_block_device`

```cpp
__device__ void encode_block_device(const int16_t* coeffs, uint8_t* buf,
                                    int& byte_pos, int& bit_pos,
                                    const HuffmanCode* dc_table,
                                    const HuffmanCode* ac_table, int& last_dc) {
```

参数解析：
- `coeffs`：64 个 int16_t 系数（ZigZag 顺序）
- `buf`：输出比特缓冲区
- `byte_pos/bit_pos`：当前写入位置（引用传递，会修改）
- `dc_table/ac_table`：Huffman 表（`__constant__` 内存）
- `last_dc`：DC 预测器（引用传递，会修改）

**DC 编码：**
```cpp
    int16_t dc = coeffs[0];
    int16_t dc_diff = dc - last_dc;
    last_dc = dc;
```

- `dc_diff` 是实际要编码的值。
- `last_dc = dc`：更新预测器为当前块的原始 DC 值（不是 diff 值）。
- **注意**：因为我们已经做了 DC 差分预处理，`coeffs[0]` 本身就是 diff。所以 `dc_diff = coeffs[0] - 0 = coeffs[0]`。

```cpp
    int dc_cat = get_category(dc_diff);
    uint16_t dc_vli = get_vli(dc_diff, dc_cat);
    write_bits(buf, byte_pos, bit_pos, dc_table[dc_cat].code, dc_table[dc_cat].length);
    write_bits(buf, byte_pos, bit_pos, dc_vli, dc_cat);
```

- 先写 DC 的 Category 对应的 Huffman 码。
- 再写 VLI（实际差值的二进制）。

**AC 编码：**
```cpp
    int last_nonzero = 0;
    for (int i = 63; i >= 1; i--) {
        if (coeffs[i] != 0) { last_nonzero = i; break; }
    }
```

- 从后往前找最后一个非零 AC。这样后面的全零区域可以一次性用 EOB 表示，而不是逐个写零。

```cpp
    int zero_run = 0;
    for (int i = 1; i <= last_nonzero; i++) {
        if (coeffs[i] == 0) {
            zero_run++;
            if (zero_run == 16) {
                write_bits(..., ac_table[0xF0].code, ac_table[0xF0].length);
                zero_run = 0;
            }
        } else {
            int ac_cat = get_category(coeffs[i]);
            uint16_t ac_vli = get_vli(coeffs[i], ac_cat);
            uint8_t rs = (zero_run << 4) | ac_cat;
            write_bits(..., ac_table[rs].code, ac_table[rs].length);
            write_bits(..., ac_vli, ac_cat);
            zero_run = 0;
        }
    }
```

- `zero_run` 记录连续零的个数。
- 满 16 个零时输出 ZRL (`0xF0`)。
- 遇到非零系数时，构造 RS 字节：`Run << 4 | Size`。
- 查 AC 表得到 Huffman 码，再写 VLI。

```cpp
    if (last_nonzero != 63) {
        write_bits(buf, byte_pos, bit_pos, ac_table[0x00].code, ac_table[0x00].length);
    }
}
```

- 如果块不是全满非零（即末尾有零），写 EOB (`0x00`)。
- 如果 `last_nonzero == 63`（最后一个 AC 也非零），则不需要 EOB。

### 4.7 `huffman_encode_mcu_kernel`

```cpp
__global__ void huffman_encode_mcu_kernel(...) {
    int mcu_x = blockIdx.x;
    int mcu_y = blockIdx.y;
    if (mcu_x >= mcus_x || mcu_y >= mcus_y) return;
    if (threadIdx.x != 0) return;
```

- Grid 尺寸 = `(mcus_x, mcus_y)`，每个 Block 对应一个 MCU。
- `threadIdx.x != 0`：只有线程 0 工作，其余 63 个线程空转。
- 为什么不用更多线程？因为每个 MCU 的 Huffman 编码是串行的（DC 预测在块间传递），而且计算量很小。

```cpp
    __shared__ uint8_t s_bits[1024];
    for (int i = 0; i < 1024; i++) s_bits[i] = 0;
```

- 共享内存缓冲区，初始化为 0。`write_bits` 使用 `|=` 依赖于这个初始零值。

```cpp
    int y_blocks_per_row = mcus_x * 2;
    int c_blocks_per_row = mcus_x;
```

- Y 块在水平方向是 MCU 宽度的 2 倍（每个 MCU 有 2 列 Y 块）。
- Cb/Cr 块在水平方向等于 MCU 宽度（每个 MCU 只有 1 列 C 块）。

```cpp
    for (int yb = 0; yb < 4; yb++) {
        int last_dc_y = 0;
        int bx = mcu_x * 2 + (yb & 1);
        int by = mcu_y * 2 + (yb >> 1);
        int block_idx = by * y_blocks_per_row + bx;
        const int16_t* coeff = y_coeffs + block_idx * 64;
        encode_block_device(coeff, s_bits, byte_pos, bit_pos,
                            d_dc_luma, d_ac_luma, last_dc_y);
    }
```

- `last_dc_y = 0`：因为已经做了全局 DC 差分预处理，每个块独立编码。
- Y 块读取顺序：Y0(左上)→Y1(右上)→Y2(左下)→Y3(右下)。

```cpp
    {
        int last_dc_cb = 0;
        int block_idx = mcu_y * c_blocks_per_row + mcu_x;
        const int16_t* coeff = cb_coeffs + block_idx * 64;
        encode_block_device(coeff, s_bits, byte_pos, bit_pos,
                            d_dc_chroma, d_ac_chroma, last_dc_cb);
    }
```

- Cb 只有一个块，索引就是 `mcu_y * mcus_x + mcu_x`。

```cpp
    uint8_t* out_ptr = mcu_outputs + mcu_idx * MAX_MCU_OUTPUT_BYTES;
    int num_bytes = byte_pos + (bit_pos > 0 ? 1 : 0);
    for (int i = 0; i < num_bytes; i++) {
        out_ptr[i] = s_bits[i];
    }
    mcu_sizes[mcu_idx] = byte_pos * 8 + bit_pos;
}
```

- 把原始比特（不填充、不 stuffing）拷贝到全局内存。
- `mcu_sizes` 记录的是**比特数**，不是字节数。

---

## 5. `bmp_reader.h` / `.cpp` — BMP 解析器

### 5.1 `#pragma pack(push, 2)`

```cpp
#pragma pack(push, 2)
typedef struct {
    uint16_t bfType;
    uint32_t bfSize;
    uint16_t bfReserved1;
    uint16_t bfReserved2;
    uint32_t bfOffBits;
} BMP_FILEHEADER;
#pragma pack(pop)
```

- BMP 文件的头部是**紧凑 packed** 的，没有编译器默认的 4 字节对齐填充。
- `#pragma pack(push, 2)` 告诉编译器：接下来的结构体按 2 字节边界对齐。
- `push/pop` 保护：只影响这段代码，不影响后面的代码。
- **为什么不用 Windows SDK 的 `BITMAPFILEHEADER`？** Windows SDK 的头文件可能定义了不同的名字或宏，为了避免冲突，我们自定义。

### 5.2 行填充处理

```cpp
    int row_bytes = out.width * 3;
    int padded_row = ((row_bytes + 3) >> 2) << 2;
    int padding = padded_row - row_bytes;
```

- BMP 规定每行必须是 **4 字节对齐**。
- `((row_bytes + 3) >> 2) << 2`：等价于 `ceil(row_bytes / 4) * 4`，是经典的位运算写法（比除法快）。
- 例如：宽度=3 像素 → 9 字节 → 填充到 12 字节，`padding = 3`。

### 5.3 行翻转

```cpp
    for (int row = 0; row < out.height; ++row) {
        int dst_row = (ih.biHeight < 0) ? row : (out.height - 1 - row);
        ...
    }
```

- BMP 可以是 **Top-Down**（`biHeight < 0`）或 **Bottom-Up**（`biHeight > 0`）。
- 大多数 BMP 是 Bottom-Up，所以需要翻转行顺序，使第 0 行对应图像顶部。

---

## 6. `jpeg_writer.h` / `.cpp` — JPEG 文件组装器

### 6.1 `write_marker`

```cpp
static void write_marker(std::ofstream& f, uint8_t marker) {
    uint8_t buf[2] = {0xFF, marker};
    f.write(reinterpret_cast<const char*>(buf), 2);
}
```

- JPEG 所有 Marker 都以 `0xFF` 开头。
- `reinterpret_cast`：把 `uint8_t*` 转换为 `const char*`，这是 C++ IO 流的要求。

### 6.2 `write_word`

```cpp
static void write_word(std::ofstream& f, uint16_t w) {
    uint8_t buf[2] = {static_cast<uint8_t>(w >> 8), static_cast<uint8_t>(w & 0xFF)};
    f.write(reinterpret_cast<const char*>(buf), 2);
}
```

- JPEG 使用 **Big-Endian**（高位字节在前）。
- `w >> 8`：高 8 位；`w & 0xFF`：低 8 位。

### 6.3 SOF0 组件定义

```cpp
    // Y: id=1, sampling=2x2, quant=0
    f.put(0x01); f.put(0x22); f.put(0x00);
    // Cb: id=2, sampling=1x1, quant=1
    f.put(0x02); f.put(0x11); f.put(0x01);
    // Cr: id=3, sampling=1x1, quant=1
    f.put(0x03); f.put(0x11); f.put(0x01);
```

- `0x22` = `0b00100010`：高 4 位是垂直采样（2），低 4 位是水平采样（2）。
- `0x11` = `0b00010001`：垂直 1，水平 1。
- 这是标准 4:2:0 的 SOF0 写法。

### 6.4 SOS 组件映射

```cpp
    f.put(0x01); f.put(0x00);  // Y: DC=0, AC=0
    f.put(0x02); f.put(0x11);  // Cb: DC=1, AC=1
    f.put(0x03); f.put(0x11);  // Cr: DC=1, AC=1
```

- `0x00` = `0b00000000`：高 4 位是 DC 表号（0），低 4 位是 AC 表号（0）。
- `0x11` = `0b00010001`：DC 表号 1，AC 表号 1。
- Y 用表 0（Luma），Cb/Cr 用表 1（Chroma）。

---

## 7. `main.cu` — 总指挥

### 7.1 量化表重排

```cpp
    uint8_t luma_quant_zz[64];
    uint8_t chroma_quant_zz[64];
    for (int i = 0; i < 64; i++) {
        luma_quant_zz[i] = h_luma_quant[h_zigzag[i]];
        chroma_quant_zz[i] = h_chroma_quant[h_zigzag[i]];
    }
```

- `h_luma_quant` 是自然顺序，`h_zigzag[i]` 把自然索引映射到 ZigZag 位置。
- 循环结束后，`luma_quant_zz[i]` 就是 ZigZag 位置 `i` 上的量化值。
- 这个数组同时用于：
  1. `cudaMemcpy` 到 GPU 给 DCT Kernel 使用
  2. `write_jpeg_file` 写入 DQT Marker

### 7.2 尺寸检查

```cpp
    if (width % 16 != 0 || height % 16 != 0) {
        fprintf(stderr, "Image dimensions must be multiples of 16\n");
        return 1;
    }
```

- 因为我们的 MCU 是 16×16，且没有实现边界填充（padding）。
- 如果要支持任意尺寸，需要加 padding logic（在右侧和底侧补像素到 16 倍数）。

### 7.3 GPU 内存分配

```cpp
    CHECK(cudaMalloc(&d_bgr, width * height * 3));
    CHECK(cudaMalloc(&d_y, width * height));
    CHECK(cudaMalloc(&d_cb, width * height));
    ...
```

- `d_` 前缀表示 device（GPU）指针。
- 这里没有使用 `cudaMallocManaged`（统一内存），因为显式 `cudaMemcpy` 在性能敏感场景下更可控。

### 7.4 DC 差分 Kernel 启动

```cpp
    compute_dc_diffs_kernel_y<<<1, 1>>>(d_y_zigzag, mcus_x, mcus_y);
    compute_dc_diffs_kernel_c<<<1, 1>>>(d_cb_zigzag, mcus_x, mcus_y);
    compute_dc_diffs_kernel_c<<<1, 1>>>(d_cr_zigzag, mcus_x, mcus_y);
```

- `<<<1, 1>>>`：只启动 1 个 Block，Block 内 1 个线程。
- 三个 Kernel 是独立的，可以并行启动（CUDA 会自动流水线化），但串行也没问题，因为计算量极小。

### 7.5 CPU 比特流拼接

```cpp
    std::vector<uint8_t> h_bitstream((total_bits + 7) / 8, 0);
    int global_bit_pos = 0;
    for (int mcu = 0; mcu < num_mcus; mcu++) {
        int bits = h_mcu_sizes[mcu];
        const uint8_t* src = h_mcu_outputs.data() + mcu * MAX_MCU_OUTPUT_BYTES;
        for (int b = 0; b < bits; b++) {
            int src_byte = b / 8;
            int src_bit = 7 - (b % 8);
            int bit = (src[src_byte] >> src_bit) & 1;

            int dst_byte = global_bit_pos / 8;
            int dst_bit = 7 - (global_bit_pos % 8);
            h_bitstream[dst_byte] |= (bit << dst_bit);
            global_bit_pos++;
        }
    }
```

- `src_bit = 7 - (b % 8)`：从每个源字节的最高位开始取比特（MSB-first）。
- `dst_bit = 7 - (global_bit_pos % 8)`：同样按 MSB-first 写入目标字节。
- `|=`：累加比特到目标字节。

### 7.6 0xFF Stuffing

```cpp
    std::vector<uint8_t> h_stuffed;
    for (int i = 0; i < global_bit_pos / 8; i++) {
        h_stuffed.push_back(h_bitstream[i]);
        if (h_bitstream[i] == 0xFF) {
            h_stuffed.push_back(0x00);
        }
    }
```

- 逐字节检查，遇到 `0xFF` 就追加 `0x00`。
- **注意**：这是在完整的连续比特流上做的全局检查，不是每个 MCU 单独做。否则 MCU 边界处的 `0xFF` 模式会被漏掉。

---

## 8. 测试文件解析

### `tests/test_colorconv.cu`

核心逻辑：
1. 读取 `../bgr8.bmp`（注意路径是相对于 `tests/` 目录的）
2. GPU 转换后把 Y/Cb/Cr 三个平面拷贝回 Host
3. CPU 用 `double` 精度计算参考值
4. 对比均值

**为什么用 `double` 做参考？** `double` 精度比 `float` 高，可以当作"真值"。

### `tests/test_dct.cu`

核心逻辑：
1. 构造 64 个值为 16 的像素块
2. 启动 `dct_quant_zigzag_kernel`
3. 检查 DC = -56，AC 全零

**为什么是 -56？**
- Level shift: 16 - 128 = -112
- 8×8 DCT 的 DC = sum of all pixels = -112 × 64 = -7168
- 但 AAN 算法的归一化：DC 实际输出是 `sum * C_norm * C_norm * 8`？不，AAN 的 `C_norm` 已经在行列变换中应用。
- 实际上，对于均匀块，AAN 的 DC 输出就是 `average * 8`。
- `average = -112`，所以 `DC = -112 * 8 = -896`。
- 量化：`round(-896 / 16) = -56`。

### `tests/test_huffman.cu`

核心逻辑：
1. 构造 4 个 Y 块（DC=-56, AC=0）+ Cb/Cr（DC=0, AC=0）
2. 启动 `huffman_encode_mcu_kernel`
3. 拷贝回 Host，打印比特数和原始字节
4. 与手工计算值 `E1 EB 87 AE 1E B8 7A 00` 对比

---

## 结语

读完本文档后，你应该能够：
- 独立解释项目中每一行关键代码的作用
- 理解 CUDA Kernel 的线程布局和数据流
- 明白为什么 Huffman 和 DC 差分要这样设计
- 有能力修改代码（如添加质量因子、支持任意尺寸）

如果还有疑问，建议配合 `WIKI.md` 中的算法原理章节反复对照阅读。
