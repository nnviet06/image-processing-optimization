<div align="center">

# image-processing-optimization

### An image filter optimized for CPU and GPU.

![C++](https://img.shields.io/badge/C++-17-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4-5C3EE8?logo=opencv&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.10+-064F8C?logo=cmake&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Overview](#overview) · [Results](#results) · [Quick start](#quick-start) · [Features](#features) · [How it works](#how-it-works) · [Limits](#limits) · [Roadmap](#roadmap) · [Docs](#docs)

</div>

## Overview

Many image filters compute each new pixel from the pixels around it. On a 4K image that adds up to
hundreds of millions of operations, but the pixels do not depend on each other, so the work can run in
parallel.

This project implements one such filter in C++ and CUDA and compares common ways to speed it up: SIMD,
multi-threading and cache tiling on the CPU, pinned memory and batching on the GPU. A scheduler then times
the CPU and the GPU on a given image and runs the faster one.

## Results

Milliseconds per image, median and range of 5 runs. Speedup is against the plain C++ version.

| Version | 3840×2160 | Speedup | 3000×2000 | Speedup |
|---|---|---|---|---|
| Plain C++ | 184 (177–203) | 1.0x | 140 (137–142) | 1.0x |
| AVX2 | 280 (267–287) | 0.7x | 202 (193–203) | 0.7x |
| Multi-threaded | 78 (76–82) | 2.4x | 56 (55–61) | 2.5x |
| Cache tiling | 197 (186–203) | 0.9x | 137 (129–143) | 1.0x |
| **CUDA** | **15.7 (15.3–16.9)** | **11.7x** | **10.6 (10.4–11.3)** | **13.2x** |
| CUDA, pinned memory | 25.8 (24.7–29.8) | 7.1x | 18.0 (17.6–18.8) | 7.8x |
| CUDA, batch of 10 | 22.6 (22.2–27.0) | 8.2x | 15.8 (15.5–16.0) | 8.9x |

- **The GPU wins on both images,** by about 5x over the best CPU version, with copies to and from the GPU included.
- **AVX2 is slower than plain C++.** The compiler already optimizes the plain version well, while the AVX2 code loads its pixels one by one before each vector step.
- **Cache tiling makes no clear difference,** and pinned memory is slower here, where every call allocates it again.

All versions give the same image as plain C++, except for at most 0.002% of pixels that are off by one gray level.

Measured on a laptop with an i7-11800H (8 cores, 16 threads) and an RTX 3050, on Ubuntu 24.04 in WSL2,
with a 15×15 Gaussian blur on grayscale images.

## Quick start

Needs an NVIDIA GPU with compute capability 8.6 or higher (RTX 30 series and later) and the
[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 13.0+. On Windows, run the same commands in
Ubuntu on WSL2.

```bash
# 1. install the build tools and OpenCV
sudo apt install g++ cmake ninja-build libopencv-dev
export PATH=/usr/local/cuda/bin:$PATH

# 2. build
cmake -G Ninja -B build .
ninja -C build

# 3. time the CPU and the GPU, then blur with the faster one
./build/gaussian_scheduler data/test1.png
```

It prints both times and the choice, and saves the result as `output_scheduler.png`.

<details>
<summary><b>Run one version</b></summary>

Each program takes an image, prints its average time and saves the result in the current folder.

| Program | Version |
|---|---|
| `gaussian_naive` | plain C++ |
| `gaussian_simd` | AVX2 |
| `gaussian_threaded` | multi-threaded |
| `gaussian_cache_aware` | cache tiling |
| `gaussian_gpu_kernel` | CUDA |
| `gaussian_gpu_optimized` | CUDA with pinned memory and a stream |
| `gaussian_gpu_batch` | CUDA, 10 copies of the image at once |

</details>

## Features

- **Plain C++.** One thread, no manual tuning. The baseline for every comparison.
- **AVX2.** Handles 8 pixels per step with vector instructions and fused multiply-add.
- **Multi-threading.** Splits the rows evenly over all hardware threads.
- **Cache tiling.** Works through the image in 64×64 tiles to keep data in the CPU cache.
- **CUDA.** One GPU thread per pixel, with a kernel for each pass.
- **Pinned memory.** Copies through page-locked memory on a CUDA stream.
- **Batching.** Sends 10 images to the GPU in one transfer and reports images per second.
- **Scheduler.** Runs the multi-threaded and the CUDA version three times each on the given image, then uses the faster one.

## How it works

A 2D Gaussian blur can be split into a horizontal and a vertical pass, so each pixel needs 15 + 15
multiplications instead of 15 × 15. Every version runs these two passes.

```mermaid
flowchart LR
    I(["Grayscale image"]) --> P["Time both,<br/>3 runs each"]
    P -->|"CPU faster"| C["Multi-threaded"]
    P -->|"GPU faster"| G["CUDA"]
    C --> H["Horizontal pass"]
    G --> H
    H --> V["Vertical pass"] --> O(["Blurred image"])
```

<details>
<summary><b>Repository map</b></summary>

```
src/cpu/naive        plain C++
src/cpu/optimized    AVX2, multi-threaded, cache tiling
src/gpu/kernels      CUDA
src/gpu/memory       CUDA with pinned memory
src/gpu/batch        CUDA, batch of 10
src/scheduler        picks the CPU or the GPU
include              shared headers
data                 test images
benchmark.py         runs the versions 5 times each and writes a CSV
```

Files ending in `_impl` are the same code without a `main`, for the scheduler.

</details>

## Limits

- **One machine, one filter, two large images.** The GPU won every time, so the image size where the CPU becomes faster is not known.
- **The scheduler is a demo.** It measures again on every run, which takes longer than the blur itself, and it ignores other work on the GPU.
- **AVX2 needs an image width that is a multiple of 8.** With other widths it writes past the end of its buffer.
- **No automated tests.** The outputs were compared once, by hand.

## Roadmap

- Check every version against plain C++ automatically
- Test sizes from 32×32 to 8K, to find where the GPU starts to win
- Load pixels directly in the AVX2 version
- Make the scheduler account for a busy GPU
- Add a second filter, to see which results carry over

## Docs

- [BENCHMARKS.md](BENCHMARKS.md): every run, how it was measured, and why older numbers were replaced

## License

[MIT](LICENSE)
