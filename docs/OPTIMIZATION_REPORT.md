# CUDA JPEG Encoder 架构与优化全记录

> **版本**: v1.0  
> **日期**: 2026-04-23  
> **目标读者**: 对 CUDA / GPU 编程感兴趣的初学者，以及希望了解图像编码优化思路的开发者  
> **硬件环境**: NVIDIA GeForce RTX 3060 Laptop GPU (130W, 6GB VRAM, WDDM)  
> **测试图像**: 2048x2048 BGR8 BMP (12MB 未压缩)

---

## 目录

1. [JPEG 编码是什么？一个给小白的故事](#1-jpeg-编码是什么一个给小白的故事)
2. [项目整体架构](#2-项目整体架构)
3. [Baseline：一切开始的地方](#3-baseline一切开始的地方)
4. [第一轮优化：消灭最大的瓶颈](#4-第一轮优化消灭最大的瓶颈)
5. [第二轮优化：榨干 GPU 的算力](#5-第二轮优化榨干-gpu-的算力)
6. [第三轮优化：把 CPU 彻底踢出流水线](#6-第三轮优化把-cpu-彻底踢出流水线)
7. [CPU 端优化：I/O 不是二等公民](#7-cpu-端优化io-不是二等公民)
8. [最终成果与极限分析](#8-最终成果与极限分析)
9. [关键设计决策与踩坑记录](#9-关键设计决策与踩坑记录)
10. [附录：如何阅读本项目的代码](#10-附录如何阅读本项目的代码)

---

## 1. JPEG 编码是什么？一个给小白的故事

### 1.1 为什么需要 JPEG？

想象你有一台 2000 万像素相机，拍一张照片。如果每个像素用 3 个字节（红、绿、蓝各 1 字节）来记录，那一张照片就是 **60MB**。你手机存几百张照片就满了。

JPEG 的作用就是：**在肉眼几乎看不出来的前提下，把照片体积压缩到原来的 1/10 甚至 1/20**。

### 1.2 JPEG 压缩的七步舞曲

JPEG 编码不是黑魔法，它是一套非常具体的数学流程。我们可以把它想象成一条工厂流水线， raw 图像从左边进去，压缩后的 `.jpg` 文件从右边出来。

#### 第一步：换颜色——RGB → YCbCr

人眼对**亮度**（明暗）非常敏感，但对**颜色**没那么敏感。

JPEG 利用这一点，把图像从 `RGB`（红绿蓝）转换成 `YCbCr`：
- **Y**：亮度（Luma），保留全部细节
- **Cb**：蓝色色差（Chroma Blue）
- **Cr**：红色色差（Chroma Red）

后面我们会重点压缩 Cb 和 Cr，因为人眼不太容易发现颜色变模糊。

#### 第二步：色度下采样（Chroma Subsampling）

这是 JPEG 的"偷工减料"第一步。既然人眼对颜色不敏感，那干脆把颜色信息的分辨率降低。

- **4:4:4**：不偷工，Cb/Cr 和 Y 一样大
- **4:2:2**：水平方向颜色分辨率减半（每 2 个像素共用 1 组颜色）
- **4:2:0**：水平和垂直方向都减半（每 2x2=4 个像素共用 1 组颜色）

4:2:0 是最常用的，它让颜色数据量减少到原来的 **1/4**，而画质损失肉眼几乎不可见。

#### 第三步：分块 + DCT（离散余弦变换）

JPEG 把图像切成很多 8x8 的小方块，然后对每个方块做一种叫 **DCT** 的数学变换。

DCT 的作用是什么？

想象你有一张 8x8 的灰度图，里面有 64 个数字。DCT 把这 64 个数字"拆开"，变成 64 个**频率系数**。

- 第一个系数叫 **DC**，代表这个方块的整体亮度（平均有多亮）
- 后面 63 个叫 **AC**，代表这个方块里的细节：越靠前的 AC 代表越"平缓"的变化，越靠后的 AC 代表越"尖锐"的细节（比如边缘、噪点）

**关键 insight**：真实照片里，大部分 8x8 方块都是平缓的，所以后面的 AC 系数通常很小，甚至为零。

#### 第四步：量化（Quantization）

这是 JPEG **有损压缩**的核心——它主动"扔掉"一些信息。

量化就是用一个 8x8 的**量化表**去除 DCT 系数。表里的数字越大，除完后的结果越接近 0。因为人眼对高频细节不敏感，所以高频位置（右下）的量化数字很大，高频系数很容易变成 0。

**质量因子（Quality Factor）** 就是控制这个量化表的缩放比例：
- 质量 100：几乎不缩放，画质最好，文件最大
- 质量 75：标准默认值，平衡画质和体积
- 质量 10：大幅缩放，块效应明显，文件最小

#### 第五步：ZigZag 扫描

量化后的 8x8 系数，里面有很多 0。如果我们按行扫描（从左到右、从上到下），0 会分散在各处。但如果按 **ZigZag（之字形）** 扫描，高频的 0 就会被"赶"到数组尾部，形成一长串连续的 0。

这对下一步的编码非常有利。

#### 第六步：DC 差分 + Huffman 编码

现在每个 8x8 块变成了 64 个数字，我们要把它们变成二进制比特流。

**DC 差分**：
相邻的两个 8x8 块通常亮度差不多，所以它们的 DC 系数也很接近。JPEG 不直接存 DC，而是存**差值**（当前块 DC - 上一个块 DC）。这样数字变得更小，更容易压缩。

**Huffman 编码**：
这是一种"用短码表示常见值，用长码表示罕见值"的技巧。比如数字 0 出现 1000 次，数字 500 只出现 1 次，那我们就给 0 分配很短的编码（比如 2 个 bit），给 500 分配很长的编码（比如 20 个 bit）。总体上，文件会变小。

AC 系数用 **Run-Length + Huffman** 编码：遇到连续 0 时，不逐个写 0，而是写"这里有 N 个 0，接下来那个非零数是 X"。

#### 第七步：0xFF 填充（Byte Stuffing）

JPEG 文件里有一种特殊标记叫 **Marker**，它们都以 `0xFF` 开头（比如 `0xFFD8` 表示文件开始，`0xFFD9` 表示文件结束）。

问题来了：如果图像数据里恰好出现一个 `0xFF`，解码器会误以为这是 Marker！

解决办法是：**在数据流中，每遇到一个 `0xFF` 字节，后面强制插入一个 `0x00`**。解码时看到 `0xFF00` 就知道"哦，这不是 Marker，就是普通的 0xFF 数据"。这叫做 **0xFF Stuffing**。

### 1.3 什么是 MCU？

前面说 JPEG 按 8x8 分块，但实际上 JPEG 是按 **MCU（Minimum Coded Unit，最小编码单元）** 来组织的。

| 采样模式 | MCU 尺寸 | 里面有几个 Y 块 | Cb/Cr 块 |
|---------|---------|--------------|---------|
| 4:4:4 | 8x8 | 1 | 各 1 |
| 4:2:2 | 16x8 | 2 | 各 1 |
| 4:2:0 | 16x16 | 4 | 各 1 |

MCU 是 JPEG 编码的"原子单位"：Huffman 编码时，一次处理一个 MCU，把里面的所有 Y 块和 Cb/Cr 块依次编码。

---

## 2. 项目整体架构

### 2.1 文件组织

```
cuda_jpeg_encoder/
├── src/
│   ├── main.cu                  # 主程序：读图 → GPU 编码 → 写文件
│   ├── main_benchmark.cu        # 30 次 in-process 基准测试
│   ├── kernels/
│   │   ├── jpeg_encoder.cuh/.cu # GPU 核函数：RGB→YCbCr, 下采样, DCT, DC差分
│   │   └── huffman_gpu.cuh/.cu  # GPU Huffman 编码 + bit compaction + stuffing
│   └── io/
│       ├── bmp_reader.h/.cpp    # BMP 文件读取（已优化为整文件 + 多线程）
│       └── jpeg_writer.h/.cpp   # JPEG 文件头写入（SOI, DQT, SOF0, DHT, SOS, EOI）
├── tests/                       # 单元测试
├── docs/
│   └── OPTIMIZATION_REPORT.md   # 本报告
└── CMakeLists.txt
```

### 2.2 数据流水线全景图

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  BMP 文件    │────▶│  CPU 读图     │────▶│ CPU Padding     │
│  (磁盘)      │     │ (多线程+整文件)│     │ (边缘像素复制)   │
└─────────────┘     └──────────────┘     └─────────────────┘
                                                   │
                                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│                           GPU 编码流水线                              │
│  ┌──────────┐   ┌────────────┐   ┌─────────────┐   ┌────────────┐  │
│  │ cudaMemcpy│──▶│ RGB→YCbCr  │──▶│ Chroma Down │──▶│ DCT+Quant  │  │
│  │  H→D     │   │  (kernel)   │   │  (kernel)   │   │  + ZigZag  │  │
│  └──────────┘   └────────────┘   └─────────────┘   └────────────┘  │
│                                                          │          │
│  ┌───────────────────────────────────────────────────────┘          │
│  ▼                                                                   │
│  ┌────────────┐   ┌─────────────┐   ┌────────────────────────────┐  │
│  │ DC Diff    │──▶│ Huffman     │──▶│ GPU Bit Compaction         │  │
│  │ (extract+  │   │ Encode      │   │ + 0xFF Stuffing            │  │
│  │  scan+     │   │ (per MCU)   │   │ (atomicOr + thrust::scan)  │  │
│  │  writeback)│   │             │   │                            │  │
│  └────────────┘   └─────────────┘   └────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                           CPU 收尾                                    │
│  ┌──────────┐     ┌──────────────────┐     ┌─────────────────────┐  │
│  │cudaMemcpy│────▶│ 写 JPEG 文件头    │────▶│ 写熵数据 + EOI       │  │
│  │  D→H     │     │ (DQT/SOF0/DHT...) │     │ (直接 fwrite)       │  │
│  └──────────┘     └──────────────────┘     └─────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.3 关键设计选择

**为什么用 CUDA，不用 CPU？**

2048x2048 的图像有约 400 万个像素。DCT 需要对 65,536 个 8x8 块做大量乘加运算。CPU 虽然有 8-16 个核心，但 GPU 有 3840 个 CUDA core，可以大规模并行处理这些相互独立的块。

**为什么 Kernel 没有全部融合成一个？**

Kernel fusion 可以减少 launch overhead，但本项目中的各个阶段有不同的并行粒度：
- RGB→YCbCr：每个像素一个 thread（2048x2048 个 thread）
- DCT：每个 8x8 块一个 block（65,536 个 block）
- Huffman：每个 MCU 一个 thread（16,384 个 thread）

强行融合会导致同步复杂化。在当前硬件下，launch overhead（~5-20 μs）远小于计算时间，所以没有做激进融合。

---

## 3. Baseline：一切开始的地方

### 3.1 最初的成绩单

2026-04-22，项目 baseline 完成。当时的性能（2048x2048, 4:2:0, 质量 75）：

| 阶段 | 耗时 | 占比 |
|------|------|------|
| DC differences | **29.58 ms** | **64.5%** |
| cudaMemcpy D→H | 5.34 ms | 11.6% |
| CPU bit compaction | 3.83 ms | 8.3% |
| cudaMemcpy H→D | 2.02 ms | 4.4% |
| RGB→YCbCr | 1.34 ms | 2.9% |
| Huffman encode | 1.68 ms | 3.7% |
| Init Huffman tables | 1.00 ms | 2.2% |
| 其他 | ~0.7 ms | ~1.5% |
| **编码总耗时** | **45.9 ms** | 100% |

### 3.2 Baseline 的代码长什么样？

**DC 差分——只用 1 个 thread 的 GPU "假并行"**：

```cpp
// src/kernels/jpeg_encoder.cu (baseline)
compute_dc_diffs_kernel_y<<<1, 1>>>(d_y_zigzag, mcus_x, mcus_y, y_blocks_per_mcu);
compute_dc_diffs_kernel_c<<<1, 1>>>(d_cb_zigzag, mcus_x, mcus_y);
compute_dc_diffs_kernel_c<<<1, 1>>>(d_cr_zigzag, mcus_x, mcus_y);
```

注意 `<<<1, 1>>>`：只启动 1 个 block，每个 block 里只有 1 个 thread。这意味着虽然有 65,536 个 DC 系数需要计算差分，但 GPU 像 CPU 一样**串行循环**处理。在拥有 3840 个 CUDA core 的 RTX 3060 上，只用了 **0.026%** 的计算资源。

**D→H 拷贝——搬运 100 多倍的空气**：

```cpp
// src/main.cu (baseline)
cudaMemcpy(h_mcu_outputs, d_mcu_outputs,
           num_mcus * MAX_MCU_OUTPUT_BYTES,  // 16,384 × 2048 = 32 MB!
           cudaMemcpyDeviceToHost);
```

每个 MCU 分配了 2048 字节的输出缓冲区（最坏情况），但实际每个 MCU 只产出约 130 bit（~16 字节）。所以拷贝了 32 MB，其中只有 264 KB 是有用的，**冗余 124 倍**。

**CPU bit compaction——单线程逐 bit 搬运**：

```cpp
// src/main.cu (baseline)
for (int mcu = 0; mcu < num_mcus; mcu++) {
    for (int b = 0; b < bits; b++) {
        // 逐 bit 提取、写入
    }
}
```

205 万 bits 全部通过单线程 CPU 循环处理，完全无法利用多核。

### 3.3 Baseline 的架构问题总结

| 问题 | 根因 | 影响 |
|------|------|------|
| DC diff 慢 | `<<<1,1>>>` 串行执行 | 占 64.5% 时间 |
| D→H 拷贝慢 | 拷贝 32 MB 无用数据 | 占 11.6% 时间 |
| CPU compaction 慢 | 单线程逐 bit 处理 | 占 8.3% 时间 |
| Huffman 表重复初始化 | 每次编码都 rebuild | 占 2.2% 时间 |

---

## 4. 第一轮优化：消灭最大的瓶颈

### 4.1 优化 1：并行化 DC 差分（29.6 ms → 0.28 ms，118 倍加速）

**思路**：DC 差分本质上是一个"前缀和"问题。如果我们把每个 8x8 块的 DC 系数按 MCU 扫描顺序提取到一个连续数组里，然后做并行前缀和（exclusive scan），最后把结果写回去，就能完全并行化。

**实现（三阶段并行）**：

```cpp
// Phase 1: 提取 DC 值（ thousands of threads 并行）
extract_dc_y_kernel<<<grid_y, block_dc>>>(d_y_zigzag, d_dc_y, mcus_x, mcus_y, y_blocks_per_mcu);

// Phase 2: GPU 并行前缀和（Thrust 库）
thrust::exclusive_scan(dc_y_ptr, dc_y_ptr + num_y_total, dc_y_diff_ptr);

// Phase 3: 写回差分结果（ thousands of threads 并行）
write_dc_diff_y_kernel<<<grid_y, block_dc>>>(d_y_zigzag, dc_y_diff, mcus_x, mcus_y, y_blocks_per_mcu);
```

这里用到了 **Thrust**——NVIDIA 官方提供的 GPU 并行算法库，类似于 C++ 的 STL，但跑在 GPU 上。`exclusive_scan` 就是并行前缀和操作。

**为什么 baseline 不直接这么做？**

因为 DC 差分要求严格的**MCU 扫描顺序**，不是简单的行优先。提取和写回 kernel 需要把 MCU 坐标 `(mcu_x, mcu_y)` 映射到实际的 block 索引，这个映射对于 4:2:0/4:2:2/4:4:4 是不同的，需要仔细处理。

**结果**：
- 4:2:0: 29.6 ms → **0.28 ms**（118x 加速）
- 与基准输出 **bit-exact 一致**

### 4.2 优化 2：GPU Byte Compaction + 消除大拷贝（5.3+3.8 ms → 5.1 ms）

**思路**：既然每个 MCU 的实际输出大小不同，那我们可以在 GPU 上先统计每个 MCU 产出了多少字节，然后用 `thrust::exclusive_scan` 计算每个 MCU 在连续缓冲区中的偏移，最后启动一个 compaction kernel 把有效数据拷贝过去。

```cpp
// Step 1: 统计每个 MCU 的字节数
compute_byte_sizes_kernel<<<(num_mcus+255)/256, 256>>>(d_mcu_sizes, d_byte_sizes, num_mcus);

// Step 2: 并行前缀和计算偏移
thrust::exclusive_scan(byte_sizes_ptr, byte_sizes_ptr + num_mcus, offsets_ptr);

// Step 3: GPU compaction
compact_mcu_kernel<<<(num_mcus+255)/256, 256>>>(
    d_mcu_outputs, d_mcu_sizes, d_mcu_offsets, num_mcus, d_compact_buffer);

// Step 4: D→H 只拷贝 compact 后的数据
cudaMemcpy(h_compact, d_compact_buffer, total_compact_bytes, cudaMemcpyDeviceToHost);
```

**收益**：
- D→H 拷贝从 32 MB 降到 ~320 KB（100 倍减少）
- 但 CPU 仍然需要做 bit-level compaction 和 0xFF stuffing

### 4.3 优化 3：Huffman 表缓存（1.0 ms → 0 ms）

**思路**：Huffman 表是固定的（JPEG 标准表），每次编码都重新构建并拷贝到 GPU 常量内存是浪费的。

```cpp
void init_huffman_tables() {
    static bool initialized = false;  // 只执行一次！
    if (initialized) return;
    initialized = true;
    // ... build and copy to device
}
```

**结果**：单进程多次编码时，首次执行后后续调用直接返回，耗时接近 0。

### 4.4 第一轮综合成果

| 指标 | 优化前 | 优化后 | 提升 |
|------|--------|--------|------|
| 编码总耗时 | **45.9 ms** | **12.6 ms** | **3.6x** |
| DC differences | 29.6 ms | 0.28 ms | 118x |
| D→H + compaction + stuffing | 9.6 ms | 5.1 ms | 1.9x |
| 输出正确性 | — | bit-exact | 完全一致 |

---

## 5. 第二轮优化：榨干 GPU 的算力

### 5.1 优化 4：Huffman 编码 Warp 级并行（2.0 ms → 0.5 ms，4-5 倍加速）

**Baseline 的 Huffman Kernel 问题**：

最初 Huffman kernel 的启动方式是 `<<<mcus_x, mcus_y>, <1,1>>>`，每个 MCU 只用 1 个 thread。2048x2048 的图像在 4:2:0 下有 16,384 个 MCU，所以启动了 16,384 个 block，每个 block 1 个 thread。

这种配置效率很低：
- GPU 的 warp 是 32 个 thread 一组执行，1 个 thread 意味着 31 个 SIMD lane 空转
- 16,384 个 block 的 launch overhead 也很大

**优化方案**：改为 1D Grid，256 threads/block，每个 thread 通过 strided loop 处理多个 MCU。

```cpp
// 优化前：<<<128, 128>, <1,1>>>  — 16384 个 block，每个 1 thread
// 优化后：<<(16384+255)/256, 256>>> — 64 个 block，每个 256 threads

__global__ void huffman_encode_mcu_kernel(...) {
    int mcu_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (; mcu_idx < num_mcus; mcu_idx += stride) {
        // 每个 thread 串行处理一个 MCU 的 bit 操作
        // ...
        mcu_sizes[mcu_idx] = byte_pos * 8 + bit_pos;
    }
}
```

**为什么没有做到 warp 内协作？**

理论上，一个 MCU 的 Huffman 编码可以让 32 个 thread 协作：thread 0 处理 DC，其他 thread 分别处理不同的 AC 系数。但这需要复杂的 shared memory bit buffer 协作机制，而且每个 MCU 的 bit 数不同，warp 内容易产生 divergence。在当前数据量下（16,384 个 MCU），"1 thread per MCU" 已经能把 Huffman 时间压到 0.5 ms，继续优化的 ROI 不高。

**结果**：
- 4:2:0: 1.99 ms → **0.49 ms**（4.0x）
- 4:2:2: 2.47 ms → **0.55 ms**（4.5x）
- 4:4:4: 5.09 ms → **0.92 ms**（5.5x）

### 5.2 优化 5：CUDA Pinned Memory（尝试，部分有效）

**思路**：用 `cudaHostRegister` 把 CPU 内存页"钉住"（pin），让 `cudaMemcpy` 可以使用 DMA 直接传输，而不需要驱动程序做额外的页拷贝。

```cpp
// 输入数据 pinning
cudaHostRegister(bmp.bgr_data.data(), width * height * 3, cudaHostRegisterDefault);

// 输出数据用 cudaMallocHost
cudaMallocHost(&h_stuffed_pinned, total_stuffed_bytes);
```

**结果**：
- H→D 几乎没有变化（~2.0 ms，已接近 PCIe 带宽极限）
- D→H 略有改善（4:2:0 2.48ms → 2.07ms）

**但后面我们发现了一个 WDDM 的大坑**（详见第 9 章）。

### 5.3 第二轮综合成果

| 指标 | 第一轮后 | 第二轮后 | 提升 |
|------|---------|---------|------|
| 编码总耗时 (4:2:0) | 12.6 ms | **10.6 ms** | 1.19x |
| 编码总耗时 (4:4:4) | 17.7 ms | **12.2 ms** | 1.46x |
| Huffman encode | 1.99 ms | 0.49 ms | 4.0x |

---

## 6. 第三轮优化：把 CPU 彻底踢出流水线

### 6.1 最大瓶颈浮现：CPU bit compaction

第二轮后，CPU bit compaction 仍然需要 **~2.2 ms**。它的工作是：
1. 从 GPU 接收 compact 后的字节数组
2. 把这些字节按 bit 粒度拼接成连续比特流
3. 扫描整个比特流，遇到 `0xFF` 就插入 `0x00`

这是纯串行操作，而且 bit 操作在 CPU 上非常慢。

### 6.2 方案：全 GPU bit-level compaction + 0xFF stuffing

这是整个项目中最复杂、最有技术含量的优化。目标是：**让 GPU 直接产出最终可以写入文件的字节流**，CPU 只负责 `fwrite`。

#### 6.2.1 GPU Bit Compaction：用 atomicOr 合并 bitstream

每个 MCU 的 Huffman 编码结果是一个字节数组 `uint8_t mcu_buf[]`，里面的 bit 是 MSB-first 排列的。不同 MCU 产出的 bit 数不同，需要把它们首尾相接拼成一个大 bitstream。

**核心难点**：MCU 之间的 bit 边界通常不在字节边界上。比如 MCU 0 产出了 130 bit（16 字节 + 2 bit），那 MCU 1 要从第 17 个字节的第 6 个 bit 开始写。

**解决方案**：`atomicOr`

```cpp
__device__ inline void atomic_or_byte(uint8_t* buf, int byte_idx, uint8_t val) {
    unsigned int* word_ptr = (unsigned int*)(buf + (byte_idx & ~3));
    int byte_in_word = byte_idx & 3;
    unsigned int mask = ((unsigned int)val) << (byte_in_word * 8);
    atomicOr(word_ptr, mask);
}
```

原理：
1. 全局 bitstream 缓冲区预先 `cudaMemset(0)`
2. 每个 thread 计算自己 MCU 的 bit 在全局 bitstream 中的位置（通过 `thrust::exclusive_scan` 得到 `bit_offsets`）
3. 把 MCU 的每个字节拆分成"全部落在一个目标字节"或"跨越两个目标字节"两种情况
4. 用 `atomicOr` 写入目标字节——因为原缓冲区是 0，OR 操作不会互相覆盖，只会在正确的 bit 位置上置 1

**为什么用 atomicOr 是安全的？**

因为 `d_mcu_outputs` 事先被 `cudaMemset(0)`，所有无效 bit 都是 0。当两个 MCU 的写入落在同一个字节时（因为 bit 偏移错位），它们各自在正确的 bit 位置上写 1，OR 合并后结果恰好正确。

```cpp
__global__ void gpu_bit_compaction_kernel(...) {
    for each MCU assigned to this thread {
        for each source byte in MCU output {
            // 计算这个 source byte 的 1-8 个有效 bit 在全局 bitstream 中的位置
            // Case 1: 全部落在一个目标字节 → 直接 atomicOr
            // Case 2: 跨越两个目标字节 → 分别 atomicOr 两个字节
        }
    }
}
```

#### 6.2.2 字节对齐

如果总 bit 数不是 8 的倍数，最后一个字节有剩余 bit。JPEG 要求这些剩余 bit 全部填 1：

```cpp
__global__ void align_last_byte_kernel(uint8_t* bitstream, int total_bits) {
    int last_byte = total_bits / 8;
    int remaining = 8 - (total_bits % 8);
    bitstream[last_byte] |= (0xFF >> (8 - remaining));
}
```

#### 6.2.3 GPU 0xFF Stuffing：Stream Compaction

这是第二轮优化后的最大难点。需要在 GPU 上完成：扫描所有字节，找到 `0xFF`，然后在每个 `0xFF` 后面插入 `0x00`。

经典算法 **Stream Compaction（流压缩）**：

```cpp
// Step 1: 标记需要 stuff 的位置
compute_stuffing_map_kernel<<<(num_bytes+255)/256, 256>>>(
    d_bitstream, num_bytes, d_needs_stuff);
// d_needs_stuff[i] = (bitstream[i] == 0xFF) ? 1 : 0

// Step 2: 并行前缀和计算每个位置的偏移
thrust::exclusive_scan(needs_ptr, needs_ptr + num_bytes, stuffed_off_ptr);

// Step 3: 并行写入最终缓冲区
gpu_stuffing_kernel<<<(num_bytes+255)/256, 256>>>(
    d_bitstream, d_needs_stuff, d_stuffed_offsets, num_bytes, d_stuffed);
```

**一个致命的 Bug 和修复**：

最初的 `gpu_stuffing_kernel` 使用了错误的偏移公式：

```cpp
// BUG!
int dst_idx = stuffed_offsets[idx];  // 错误：这是"前面有多少个 0xFF"
out_stuffed[dst_idx] = bitstream[idx];
if (needs_stuff[idx]) out_stuffed[dst_idx + 1] = 0x00;
```

问题：如果 byte 0 是 `0xFF`，thread 0 写入 `out_stuffed[0]=0xFF, out_stuffed[1]=0x00`。byte 1 不是 `0xFF`，thread 1 写入 `out_stuffed[0]=byte1`——**把 thread 0 写的 `0x00` 覆盖了！**

正确的公式应该是：

```cpp
// CORRECT
int dst_idx = idx + stuffed_offsets[idx];  // 原位置 + 前面插入的 0x00 数量
out_stuffed[dst_idx] = bitstream[idx];
if (needs_stuff[idx]) out_stuffed[dst_idx + 1] = 0x00;
```

### 6.3 第三轮综合成果

| 阶段 | 第二轮后 | 第三轮后 | 提升 |
|------|---------|---------|------|
| CPU bit compaction | 2.17 ms | — | 完全消除 |
| 0xFF stuffing | 0.53 ms | — | 完全消除 |
| GPU compaction + D→H | 2.07 ms | **0.95 ms** | 2.2x |
| D→H stuffed | — | 0.54 ms | 新增 |
| **编码总耗时 (4:2:0)** | **10.6 ms** | **~7.5 ms** | **1.4x** |

**三轮累计**：45.9 ms → 7.5 ms，**总体提升 6.1 倍**。

---

## 7. CPU 端优化：I/O 不是二等公民

GPU 编码已经压到 7.5 ms，但 end-to-end 时间还很长。问题出在 CPU 端：

### 7.1 BMP 读取优化（20+ ms → 7 ms，3 倍加速）

**Baseline 的问题**：使用 `std::ifstream` 逐行读取，每次 `read` + `seekg` 都是一个系统调用。2048 行图像需要 2048 次系统调用。

**优化**：改用 `fread` 一次性把整个文件读入内存，然后用 OpenMP 多线程并行处理行拷贝和垂直翻转。

```cpp
// 整文件读取（1 次系统调用）
std::vector<uint8_t> file_data(file_size);
fread(file_data.data(), 1, file_size, fp);

// 并行行拷贝 + 垂直翻转
#pragma omp parallel for schedule(static)
for (int row = 0; row < out.height; ++row) {
    int dst_row_idx = top_down ? row : (out.height - 1 - row);
    memcpy(dst_row, src_row, row_bytes);
}
```

### 7.2 Padding 优化

对于非 16 倍数尺寸的图像，需要边缘 padding。同样用 OpenMP 并行化：

```cpp
#pragma omp parallel for schedule(static)
for (int y = 0; y < orig_height; y++) {
    memcpy(...);           // 复制原始行
    // 右侧边缘像素复制
}
#pragma omp parallel for schedule(static)
for (int y = orig_height; y < padded_h; y++) {
    memcpy(...);           // 底部边缘行复制
}
```

### 7.3 end-to-end 最终成果

30 次 in-process benchmark（排除 CUDA context init）：

| 指标 | 耗时 |
|------|------|
| Read BMP | 7.1 ms（一次性） |
| **Run 1 (warmup)** | **272.5 ms**（含 CUDA context init） |
| **Best** | **5.3 ms** |
| **Avg (excl warmup)** | **6.2 ms** |

---

## 8. 最终成果与极限分析

### 8.1 性能演进时间线

```
45.9 ms ─┬─ Baseline
         │
12.6 ms ─┼─ Round 1: 并行 DC diff + GPU byte compaction + Huffman cache
         │
10.6 ms ─┼─ Round 2: Huffman warp 并行 + pinned memory
         │
 7.5 ms ─┼─ Round 3: 全 GPU bit compaction + stuffing
         │
 6.2 ms ─┘ Final: CPU I/O 优化 + in-process benchmark
```

### 8.2 各阶段最终耗时分解（2048x2048, 4:2:0）

| 阶段 | 耗时 | 说明 |
|------|------|------|
| cudaMemcpy H→D | ~2.0 ms | PCIe 3.0 x16 带宽极限，软件无法优化 |
| RGB→YCbCr | ~1.4 ms | 已接近显存带宽极限 |
| Chroma downsample | ~0.1 ms | 可忽略 |
| DCT+Quant+ZigZag | ~0.5 ms | AAN DCT 高度优化 |
| DC differences | ~0.3 ms | Thrust scan 并行化 |
| Huffman encode | ~0.5 ms | 256 threads/block |
| GPU bit compaction + stuffing | ~1.0 ms | atomicOr + stream compaction |
| D→H stuffed | ~0.5 ms | 仅 ~264 KB |
| **GPU 编码总计** | **~7.5 ms** | |

### 8.3 为什么 <1ms 几乎不可能？

| 瓶颈 | 耗时 | 能否优化？ |
|------|------|-----------|
| H→D memcpy (12MB) | ~2.0 ms | **不能**，PCIe 带宽硬件限制 |
| RGB→YCbCr (4M px) | ~1.4 ms | 向量读取可省 ~0.3ms |
| DCT + Quant + ZZ | ~0.5 ms | 已极致 |
| Huffman + compaction | ~1.5 ms | 已极致 |
| 其他开销 | ~1.0 ms | kernel launch, sync |
| **理论下限** | **~6.0 ms** | |

要在 RTX 3060 Laptop 上达到 <1ms，需要：
- 桌面级 GPU（RTX 4090 带宽高 3-4 倍）
- TCC 驱动模型（消除 WDDM 开销）
- 更高 PCIe 版本（4.0/5.0）

---

## 9. 关键设计决策与踩坑记录

### 9.1 为什么用 AAN DCT 而不是直接矩阵乘法？

AAN（Arai-Agui-Nakajima）算法只需要 29 次乘法和 148 次加法，而直接矩阵乘法需要 1024 次乘法和 896 次加法。AAN 在 GPU 上快 3-4 倍。

### 9.2 为什么 DCT kernel 用 `__shared__` memory？

每个 8x8 块需要 64 个 float 做行变换和列变换。如果用 global memory，每次读写需要几百个时钟周期。用 `__shared__`（GPU 上的 L1 缓存级别内存）可以把延迟降到几个周期。

### 9.3 WDDM 驱动的坑：cudaHostRegister 为什么反而更慢？

Windows 的 WDDM（Windows Display Driver Model）驱动架构下，CUDA 的内存管理需要经过 Windows 内核调度。`cudaHostRegister` 需要在 WDDM 层面建立页表映射，这个过程在 Windows 上极其缓慢（~90 ms）。

我们在测试中发现：第一次 CUDA API 调用（无论是 `cudaMalloc` 还是 `cudaHostRegister`）都会触发 CUDA Context 初始化，耗时约 90 ms。这不是代码问题，是 WDDM 的固有开销。

**解决方案**：单进程多次编码（`main_benchmark.cu`），只付一次初始化代价。

### 9.4 为什么 GPU stuffing kernel 必须用 `idx + prefix_sum`？

这是一个经典的并行算法陷阱。前缀和给出的是"我前面有多少个元素"，但在 stream compaction 中，输出位置 = 原始位置 + 插入的元素数。如果直接用前缀和作为输出位置，多个 thread 会写入同一个地址。

### 9.5 为什么 Huffman kernel 不用 `__shared__`？

每个 MCU 独立编码，没有跨 MCU 的数据共享需求。`__shared__` 只会增加 bank conflict 风险，不如直接写 global memory 简单高效。

---

## 10. 附录：如何阅读本项目的代码

### 10.1 推荐阅读顺序

1. `src/io/bmp_reader.cpp` — 最简单的文件 I/O，了解 BMP 格式
2. `src/io/jpeg_writer.cpp` — 了解 JPEG 文件结构（Marker 顺序）
3. `src/kernels/jpeg_encoder.cu` — GPU 流水线核心（RGB→YCbCr, DCT, DC diff）
4. `src/kernels/huffman_gpu.cu` — 最复杂的部分（Huffman + bit compaction + stuffing）
5. `src/main.cu` — 总控流程，看各个阶段如何串联
6. `src/main_benchmark.cu` — 性能测试入口

### 10.2 关键 CUDA 概念速查

| 概念 | 含义 | 本项目中的应用 |
|------|------|--------------|
| `__global__` | GPU 核函数，从 CPU 调用 | 所有 kernel 都用这个修饰 |
| `__device__` | GPU 设备函数，从 GPU 调用 | `get_category`, `write_bits` |
| `__shared__` | 块内共享内存 | DCT 的 8x8 中间结果 |
| `__constant__` | 只读常量内存 | Huffman 编码表 |
| `atomicOr` | 原子按位或 | bit compaction 合并字节 |
| `thrust::exclusive_scan` | 并行前缀和 | DC diff 偏移计算、stuffing 偏移计算 |
| `dim3` | 三维网格/块尺寸 | `<<<grid, block>>>` 的启动参数 |

### 10.3 编译与运行

```bash
# 编译主程序
cmake -B build -S .
cmake --build . --config Release

# 运行
./jpeg_encoder input.bmp output.jpg [quality] [420/422/444]

# 运行基准测试（30 次 in-process）
./benchmark input.bmp output.jpg 75 30
```

---

## 写在最后

这个项目从最初的 45.9 ms 到最终的 6.2 ms，走了三轮优化。每一轮都是**先测量，再分析瓶颈，再针对性优化**——没有任何"我觉得这里慢所以改一下"的盲目操作。

最大的教训是：**优化必须基于数据**。如果没有 CUDA Event 计时，我们根本不会发现 DC diff 占 64% 的时间；如果没有 D→H 带宽分析，我们也不会发现拷贝了 124 倍的冗余数据。

另一个教训是：**知道何时停止**。在 RTX 3060 Laptop 上，7 ms 已经接近硬件极限。继续投入时间优化 RGB→YCbCr 的向量化读取，可能只能省 0.3 ms，ROI 太低。

希望这份报告能帮助你理解 CUDA JPEG 编码的完整流程，以及 GPU 性能优化的思维方式。
