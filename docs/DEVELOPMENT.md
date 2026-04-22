# 开发扩展指南

> 本文档手把手教你修改和扩展这个 CUDA JPEG Encoder。读完之后，你应该能够自己添加新功能。

---

## 目录

1. [如何添加质量因子 (Quality Factor)](#1-如何添加质量因子-quality-factor)
2. [如何支持任意图像尺寸](#2-如何支持任意图像尺寸)
3. [如何添加 CUDA Event 性能计时](#3-如何添加-cuda-event-性能计时)
4. [如何添加 422--444-采样支持](#4-如何添加-422--444-采样支持)
5. [如何调整 Huffman 表](#5-如何调整-huffman-表)
6. [代码规范与提交检查清单](#6-代码规范与提交检查清单)

---

## 1. 如何添加质量因子 (Quality Factor)

**目标**：让用户通过命令行参数 `-q 85` 来控制 JPEG 质量，范围 1~100。

### 1.1 原理

JPEG 标准提供的是 50% 质量下的量化表。实际应用中，我们通过**缩放**量化表来调整质量：

```
Q_new[i] = clamp( Q_standard[i] * scale , 1, 255 )
```

- 质量 100：scale → 0（但最小限制为 1，所以无损不可能）
- 质量 50：scale = 1.0（标准表）
- 质量 1：scale 很大，量化很粗

**scale 计算公式**（libjpeg-turbo 使用的公式）：

```cpp
float scale;
if (quality < 50)
    scale = 50.0f / quality;
else
    scale = 2.0f - quality / 50.0f;
```

### 1.2 修改步骤

**Step 1**：在 `main.cu` 中添加命令行参数解析

```cpp
// 在 main() 开头添加
int quality = 75;  // 默认质量
if (argc > 3) {
    quality = atoi(argv[3]);
    if (quality < 1 || quality > 100) {
        fprintf(stderr, "Quality must be between 1 and 100\n");
        return 1;
    }
}
```

**Step 2**：添加量化表缩放函数（放在 `main.cu` 或新建 `utils.h`）

```cpp
void scale_quant_table(uint8_t* dst, const uint8_t* src, int quality) {
    float scale;
    if (quality < 50)
        scale = 50.0f / quality;
    else
        scale = 2.0f - quality / 50.0f;

    for (int i = 0; i < 64; i++) {
        int v = (int)roundf(src[i] * scale);
        if (v < 1) v = 1;
        if (v > 255) v = 255;
        dst[i] = (uint8_t)v;
    }
}
```

**Step 3**：修改量化表初始化逻辑

```cpp
// 原来：
// uint8_t luma_quant_zz[64];
// for (...) luma_quant_zz[i] = h_luma_quant[h_zigzag[i]];

// 改为：
uint8_t luma_quant_natural[64];
uint8_t chroma_quant_natural[64];
scale_quant_table(luma_quant_natural, h_luma_quant, quality);
scale_quant_table(chroma_quant_natural, h_chroma_quant, quality);

uint8_t luma_quant_zz[64];
uint8_t chroma_quant_zz[64];
for (int i = 0; i < 64; i++) {
    luma_quant_zz[i] = luma_quant_natural[h_zigzag[i]];
    chroma_quant_zz[i] = chroma_quant_natural[h_zigzag[i]];
}
```

**Step 4**：重新编译测试

```bash
nvcc -O2 -std=c++17 ... -o jpeg_encoder ...
./jpeg_encoder input.bmp output.jpg 85
```

### 1.3 验证效果

| Quality | 预期文件大小 | 预期 PSNR |
|---------|-------------|-----------|
| 95 | ~400 KB | ~40 dB |
| 75 | ~200 KB | ~36 dB |
| 50 | ~130 KB | ~35 dB |
| 25 | ~80 KB | ~30 dB |
| 10 | ~50 KB | ~25 dB |

---

## 2. 如何支持任意图像尺寸

**目标**：让程序接受宽度/高度不是 16 倍数的图像。

### 2.1 问题分析

当前代码假设：
- 图像宽度是 16 的倍数（MCU 宽度）
- 图像高度是 16 的倍数（MCU 高度）

如果不是，最右侧/最底侧的像素无法构成完整的 8×8 块（DCT 要求）或 16×16 MCU。

### 2.2 解决思路：Padding（填充）

在将图像传给 GPU 之前，把尺寸**向上取整到 16 的倍数**，缺失的像素用最后一行/列的值（或黑色）填充。

```
原图: 1920 x 1080
 padded_width  = ceil(1920 / 16) * 16 = 1920  (刚好整除)
 padded_height = ceil(1080 / 16) * 16 = 1088  (需要底部填充 8 像素)
```

### 2.3 修改步骤

**Step 1**：修改 `bmp_reader.cpp` 或 `main.cu`，添加 padding 逻辑

```cpp
// 在 read_bmp 之后
int padded_w = ((width + 15) / 16) * 16;
int padded_h = ((height + 15) / 16) * 16;

if (padded_w != width || padded_h != height) {
    std::vector<uint8_t> padded_data(padded_w * padded_h * 3);
    for (int y = 0; y < height; y++) {
        // 复制原有行
        memcpy(padded_data.data() + y * padded_w * 3,
               bmp.bgr_data.data() + y * width * 3,
               width * 3);
        // 右侧填充：复制最后一个像素的值
        for (int x = width; x < padded_w; x++) {
            int src_idx = (y * width + (width - 1)) * 3;
            int dst_idx = (y * padded_w + x) * 3;
            padded_data[dst_idx]     = bmp.bgr_data[src_idx];
            padded_data[dst_idx + 1] = bmp.bgr_data[src_idx + 1];
            padded_data[dst_idx + 2] = bmp.bgr_data[src_idx + 2];
        }
    }
    // 底部填充：复制最后一行
    for (int y = height; y < padded_h; y++) {
        memcpy(padded_data.data() + y * padded_w * 3,
               padded_data.data() + (height - 1) * padded_w * 3,
               padded_w * 3);
    }
    bmp.bgr_data = std::move(padded_data);
    bmp.width = padded_w;
    bmp.height = padded_h;
}
```

**Step 2**：修改 `main.cu` 中的尺寸检查

```cpp
// 删除或注释掉这行：
// if (width % 16 != 0 || height % 16 != 0) { ... }
```

**Step 3**：在 `write_jpeg_file` 中写入**原始尺寸**而非 padded 尺寸

因为 JPEG 文件头 (`SOF0`) 应该记录实际的图像尺寸，解码器只解码这么多像素。填充的像素在编码时存在，但解码器不会显示它们。

```cpp
// main.cu 中调用 write_jpeg_file 时传入原始 width/height
// 而不是 padded 后的尺寸
```

### 2.4 更优雅的方案：GPU 端 Padding

上面的方案在 CPU 端做 padding，需要额外的内存拷贝。更优的方案是在 `rgb_to_ycbcr_kernel` 中处理边界：

```cpp
__global__ void rgb_to_ycbcr_kernel(...) {
    int x = ...;
    int y = ...;
    if (x >= img_width || y >= img_height) {
        // 越界线程：复制边缘像素或写 0
        int clamped_x = min(x, img_width - 1);
        int clamped_y = min(y, img_height - 1);
        // ... 使用 clamped 坐标读取
    }
}
```

但这需要把原始尺寸传给 GPU，改动更大。对于学习项目，CPU 端 padding 更简单明了。

---

## 3. 如何添加 CUDA Event 性能计时

**目标**：精确测量每个 GPU 步骤的耗时（毫秒级）。

### 3.1 原理

CUDA Event 是 GPU 上的"时间戳"，可以记录 GPU 任务队列中的时间点。

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
kernel<<<grid, block>>>(...);
cudaEventRecord(stop);
cudaEventSynchronize(stop);

float elapsed_ms;
cudaEventElapsedTime(&elapsed_ms, start, stop);
```

### 3.2 修改 main.cu

在 `main.cu` 顶部添加 Event 创建：

```cpp
cudaEvent_t evt_start, evt_stop;
cudaEventCreate(&evt_start);
cudaEventCreate(&evt_stop);

auto time_kernel = [&](const char* name, auto&& lambda) {
    cudaEventRecord(evt_start);
    lambda();
    cudaEventRecord(evt_stop);
    cudaEventSynchronize(evt_stop);
    float ms;
    cudaEventElapsedTime(&ms, evt_start, evt_stop);
    printf("[%s] %.3f ms\n", name, ms);
};
```

然后包裹每个 Kernel 调用：

```cpp
time_kernel("RGB->YCbCr", [&]() {
    rgb_to_ycbcr_kernel<<<grid_rgb, block_rgb>>>(...);
    cudaGetLastError();
});

time_kernel("Downsample", [&]() {
    chroma_downsample_kernel<<<grid_ds, block_ds>>>(...);
    cudaGetLastError();
});

// ... 以此类推
```

### 3.3 典型性能数据（2048×2048）

| 步骤 | 预期耗时 |
|------|----------|
| RGB→YCbCr | ~0.1 ms |
| Downsample | ~0.05 ms |
| DCT+Quant+ZigZag (Y) | ~1 ms |
| DCT+Quant+ZigZag (CbCr) | ~0.5 ms |
| DC Diff | ~0.01 ms |
| Huffman Encode | ~5 ms |
| cudaMemcpy D→H | ~2 ms |
| CPU Bit Compaction | ~5 ms |
| File Write | ~10 ms |

**注意**：第一次 CUDA 调用会有**上下文初始化开销**（约 100~200ms），所以第一次测量的时间不准。建议先做一次 warm-up（如空 Kernel 或内存拷贝），再开始正式计时。

---

## 4. 如何添加 4:2:2 / 4:4:4 采样支持

### 4.1 采样模式对比

| 模式 | Y 采样 | Cb/Cr 采样 | MCU 结构 |
|------|--------|-----------|----------|
| 4:4:4 | 1:1 | 1:1 | 1Y + 1Cb + 1Cr (8×8) |
| 4:2:2 | 1:1 | 水平 1:2 | 2Y + 1Cb + 1Cr (16×8) |
| 4:2:0 | 1:1 | 水平+垂直 1:2 | 4Y + 1Cb + 1Cr (16×16) |

当前项目只实现了 4:2:0。

### 4.2 修改思路

**4:2:2 的关键改动：**

1. **下采样 Kernel**：只对水平方向做 2:1 平均（每两个像素平均成一个）。
   ```cpp
   // 原来 4:2:0：(a+b+c+d)/4
   // 4:2:2：(a+b)/2
   ```

2. **MCU 结构**：每个 MCU 是 16×8 像素（2 个 Y 块横向排列，1 个 Cb，1 个 Cr）。
   - `mcus_x = width / 16`
   - `mcus_y = height / 8`
   - 每个 MCU：2 个 Y 块（而非 4 个）

3. **Huffman Kernel**：Y 块循环从 4 改为 2。
   ```cpp
   for (int yb = 0; yb < 2; yb++) { ... }
   ```

4. **SOF0 Marker**：Y 的采样因子改为 `0x21`（水平 2，垂直 1）。
   ```cpp
   f.put(0x01); f.put(0x21); f.put(0x00);  // Y: 2x1
   ```

**4:4:4 的关键改动：**

1. 不需要色度下采样。
2. 每个 MCU = 8×8 = 1Y + 1Cb + 1Cr。
3. SOF0 中 Y/Cb/Cr 的采样因子都是 `0x11`。

### 4.3 建议的实现方式

不要直接改现有代码，而是添加一个 `SamplingMode` 枚举：

```cpp
enum class SamplingMode { YUV444, YUV422, YUV420 };
```

然后封装一个 `MCULayout` 类，根据采样模式返回：
- 每个 MCU 的 Y 块数
- MCU 的像素宽高
- Cb/Cr 下采样核函数指针

这样 `main.cu` 的 pipeline 逻辑可以保持不变，只切换参数。

---

## 5. 如何调整 Huffman 表

### 5.1 自定义 Huffman 表

JPEG 允许使用自定义 Huffman 表，但 Baseline 标准要求表必须符合 Canoncial Huffman 的约束（即可以通过 BITS/VALS 描述）。

当前代码使用的是**标准默认表**（K.3 和 K.4 表），适用于大多数图像。

### 5.2 生成优化表

如果要针对特定图像优化 Huffman 表：

1. **统计阶段**：扫描所有 MCU 的 DC/AC 符号频率。
2. **建表阶段**：根据频率构建 Huffman 树，生成 BITS/VALS。
3. **编码阶段**：用新表重新编码。

但注意：JPEG 标准规定，如果使用了自定义表，必须在 DHT Marker 中完整传输。

### 5.3 代码中的修改点

在 `huffman_gpu.cu` 中，修改 `dc_luma_bits/vals` 等数组即可。

**重要**：`build_huffman_table` 假设输入的 BITS/VALS 是合法的。如果输入不合法（如码长超过 16 位），程序行为未定义。

---

## 6. 代码规范与提交检查清单

### 6.1 添加新 Kernel 的检查清单

- [ ] Grid/Block 维度是否合理？（是否覆盖全部数据？是否有线程浪费？）
- [ ] 是否处理了边界情况？（`if (x >= width) return;`）
- [ ] 共享内存使用是否会导致 Bank Conflict？
- [ ] `__syncthreads()` 是否放在正确的位置？
- [ ] 是否有全局内存的合并访问（Coalesced Access）？

### 6.2 调试新功能的检查清单

- [ ] 单元测试是否通过？
- [ ] PSNR 是否退化？（与基准对比）
- [ ] 文件大小是否合理？
- [ ] `verify_output.py` 是否报告 PASS？
- [ ] 不同尺寸/不同内容的图像是否都正确？

### 6.3 性能优化检查清单

- [ ] 是否使用了 `__shared__` 减少全局内存访问？
- [ ] 常量（如量化表）是否放在 `__constant__` 内存？
- [ ] 循环中是否避免了重复的除法/模运算？
- [ ] 条件分支是否导致 Warp Diverge？（尽量让同一 Warp 内线程走相同分支）

---

## 结语

扩展这个项目的过程，就是深入理解 JPEG 标准和 GPU 编程的过程。建议每次只修改一个功能点，添加对应的单元测试，确保正确性后再进行下一个功能。

如有疑问，先查阅 `WIKI.md` 和 `CODE_WALKTHROUGH.md` 中的相关章节。
