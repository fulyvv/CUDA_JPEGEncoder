# 构建指南 (Build Guide)

本文档提供 Windows 和 Linux 下的详细构建步骤，以及常见编译错误的解决方法。

---

## 目录

1. [环境要求](#1-环境要求)
2. [Windows 构建](#2-windows-构建)
   - 2.1 使用 NVCC 直接编译（最快上手）
   - 2.2 使用 CMake + Visual Studio
3. [Linux 构建](#3-linux-构建)
   - 3.1 使用 NVCC 直接编译
   - 3.2 使用 CMake + Make/Ninja
4. [常见问题](#4-常见问题)

---

## 1. 环境要求

| 组件 | 最低版本 | 说明 |
|------|----------|------|
| CUDA Toolkit | 11.0 | 需要支持 C++17 的 nvcc |
| CMake | 3.18 | 若使用 CMake 构建 |
| C++ 编译器 | 见下表 | Host 编译器 |

**Host 编译器要求：**

| 平台 | 推荐编译器 | 说明 |
|------|-----------|------|
| Windows | MSVC 2019/2022 | Visual Studio Community 或 Build Tools 均可 |
| Linux | GCC 7+ 或 Clang 9+ | 需要完整 C++17 支持 |

**验证 CUDA 安装：**

```bash
nvcc --version
```

应输出类似：
```
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2023 NVIDIA Corporation
Built on ...
Cuda compilation tools, release 12.x, V12.x.x
```

---

## 2. Windows 构建

### 2.1 使用 NVCC 直接编译（最快上手）

适合快速测试，不需要安装 CMake。

**步骤 1：打开 "x64 Native Tools Command Prompt"**

- 如果使用 Visual Studio：开始菜单 → "x64 Native Tools Command Prompt for VS 2022"
- 如果使用 Build Tools：开始菜单 → "Developer Command Prompt for VS 2022"

**步骤 2：进入项目目录**

```cmd
cd F:\ClaudeCode\jpeg_encode_cuda\cuda_jpeg_encoder
```

**步骤 3：编译主程序**

```cmd
nvcc -O2 -std=c++17 -Xcompiler "/Zc:preprocessor" -I src -o jpeg_encoder.exe ^
  src\main.cu ^
  src\kernels\jpeg_encoder.cu ^
  src\kernels\huffman_gpu.cu ^
  src\io\bmp_reader.cpp ^
  src\io\jpeg_writer.cpp
```

- `-O2`：开启优化
- `-std=c++17`：C++17 标准（Thrust 需要）
- `-Xcompiler "/Zc:preprocessor"`：MSVC 预处理器的兼容性标志（CUDA 12+ / CCCL 需要）
- `-I src`：添加 include 路径
- `^`：Windows cmd 的行续符（相当于 Linux 的 `\`）

**步骤 4：编译测试程序**

```cmd
nvcc -O2 -std=c++17 -Xcompiler "/Zc:preprocessor" -I src -o tests\test_colorconv.exe ^
  tests\test_colorconv.cu ^
  src\kernels\jpeg_encoder.cu ^
  src\io\bmp_reader.cpp ^
  src\io\jpeg_writer.cpp

nvcc -O2 -std=c++17 -Xcompiler "/Zc:preprocessor" -I src -o tests\test_dct.exe ^
  tests\test_dct.cu ^
  src\kernels\jpeg_encoder.cu

nvcc -O2 -std=c++17 -Xcompiler "/Zc:preprocessor" -I src -o tests\test_huffman.exe ^
  tests\test_huffman.cu ^
  src\kernels\jpeg_encoder.cu ^
  src\kernels\huffman_gpu.cu
```

**步骤 5：运行**

```cmd
jpeg_encoder.exe ..\bgr8.bmp output.jpg
```

### 2.2 使用 CMake + Visual Studio

适合正式开发，可管理多个构建配置（Debug/Release）。

**步骤 1：确保 CMake 和 Visual Studio 已安装**

```cmd
cmake --version
```

**步骤 2：创建构建目录并配置**

```cmd
mkdir build
cd build

cmake .. -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_CUDA_ARCHITECTURES=86
```

- `-G "Visual Studio 17 2022"`：指定生成器（根据你的 VS 版本调整）
  - VS 2019: `"Visual Studio 16 2019"`
  - VS 2022: `"Visual Studio 17 2022"`
- `-A x64`：64 位架构
- `-DCMAKE_CUDA_ARCHITECTURES=86`：指定 GPU 架构（见下表）

**GPU 架构对照表：**

| GPU 架构 | 计算能力 | CMAKE_CUDA_ARCHITECTURES |
|----------|----------|--------------------------|
| Maxwell | 5.0, 5.2 | 52 |
| Pascal | 6.0, 6.1 | 61 |
| Turing | 7.5 | 75 |
| Ampere | 8.0, 8.6 | 80 / 86 |
| Ada Lovelace | 8.9 | 89 |
| Hopper | 9.0 | 90 |

**查看你的 GPU 计算能力：**

```cmd
nvidia-smi
```

然后对照 [CUDA Wiki](https://en.wikipedia.org/wiki/CUDA) 查找对应的计算能力。

**步骤 3：构建**

```cmd
cmake --build . --config Release
```

输出将在 `build\Release\` 目录下。

**步骤 4：运行**

```cmd
Release\jpeg_encoder.exe ..\bgr8.bmp output.jpg
```

---

## 3. Linux 构建

### 3.1 使用 NVCC 直接编译

```bash
cd cuda_jpeg_encoder

nvcc -O2 -std=c++17 -I src -o jpeg_encoder \
  src/main.cu \
  src/kernels/jpeg_encoder.cu \
  src/kernels/huffman_gpu.cu \
  src/io/bmp_reader.cpp \
  src/io/jpeg_writer.cpp
```

Linux 下不需要 `-Xcompiler "/Zc:preprocessor"`（这是 MSVC 特有的）。

运行：

```bash
./jpeg_encoder ../bgr8.bmp output.jpg
```

### 3.2 使用 CMake + Make

```bash
mkdir build && cd build

cmake .. -DCMAKE_CUDA_ARCHITECTURES=86

make -j$(nproc)
```

或使用 Ninja（更快）：

```bash
cmake .. -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86
ninja
```

运行：

```bash
./jpeg_encoder ../bgr8.bmp output.jpg
```

---

## 4. 常见问题

### Q1: `nvcc` 不是内部或外部命令

**原因**：CUDA 的 bin 目录不在 PATH 环境变量中。

**解决**：

方法 A（推荐）：使用 "Developer Command Prompt"（它自动配置了 PATH）。

方法 B：手动添加 PATH：
```cmd
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin;%PATH%
```

### Q2: 编译错误 `C1083: 无法打开包括文件: "cooperative_groups.h"`

**原因**：CUDA 版本太旧，不支持 C++17  cooperative_groups。

**解决**：升级 CUDA Toolkit 到 11.0+。

### Q3: 错误 `__assert_fail` 或 Thrust 头文件报错

**原因**：Windows 下 MSVC 预处理器与 CUDA 头文件不兼容。

**解决**：确保添加了 `-Xcompiler "/Zc:preprocessor"`。

### Q4: 链接错误 `unresolved external symbol`

**原因**：`jpeg_writer.cpp` 或 `bmp_reader.cpp` 没有被编译进目标。

**解决**：检查编译命令是否包含了所有 `.cpp` 文件。

### Q5: 运行时错误 `CUDA Error ... out of memory`

**原因**：GPU 显存不足。

**解决**：
- 检查输入图像是否过大
- 使用 `nvidia-smi` 查看显存占用
- 本项目 2048×2048 仅需约 30MB 显存，任何现代 GPU 都应足够

### Q6: CMake 配置时找不到 CUDA

**解决**：显式指定 CUDA 路径：
```cmd
cmake .. -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.2/bin/nvcc.exe"
```

### Q7: 输出图片打不开或显示异常

**原因**：通常是比特流拼接错误或 DC 差分顺序错误。

**解决**：运行 `python scripts/verify_output.py output.jpg` 检查文件结构。如果 JPEG 结构完整但图像内容错误，请参考 `WIKI.md` 的调试技巧章节。

---

## 附录：一键构建脚本

### Windows (PowerShell)

```powershell
$ErrorActionPreference = "Stop"

$flags = @("-O2", "-std=c++17", "-Xcompiler", "`/Zc:preprocessor`", "-I", "src")
$src = @("src/main.cu", "src/kernels/jpeg_encoder.cu", "src/kernels/huffman_gpu.cu", "src/io/bmp_reader.cpp", "src/io/jpeg_writer.cpp")

& nvcc @flags -o jpeg_encoder.exe @src

Write-Host "Build complete: jpeg_encoder.exe"
```

### Linux (Bash)

```bash
#!/bin/bash
set -e

FLAGS="-O2 -std=c++17 -I src"
SRC="src/main.cu src/kernels/jpeg_encoder.cu src/kernels/huffman_gpu.cu src/io/bmp_reader.cpp src/io/jpeg_writer.cpp"

nvcc $FLAGS -o jpeg_encoder $SRC

echo "Build complete: jpeg_encoder"
```
