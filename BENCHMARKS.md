# Benchmarks

## Setup

- **Machine:** laptop with an i7-11800H (8 cores, 16 threads) and an RTX 3050, Ubuntu 24.04 in WSL2.
- **Build:** g++ 13.3 and CUDA 13.0, Release (`-O3`).
- **Work:** 15×15 Gaussian blur, sigma 2.0, on grayscale images. GPU times include the copies to and from the GPU.
- **One run** is one start of the program: a warm-up, then the average of 5 blurs, or of 3 batches of 10 images.

The versions ran one after another in each round, for 5 rounds. Times are milliseconds per image.

## Results

### test1.png, 3840×2160

| Version | Median | Speedup | Runs |
|---|---|---|---|
| Plain C++ | 184.4 | 1.0x | 202.8, 184.4, 179.8, 197.9, 176.5 |
| AVX2 | 280.0 | 0.7x | 287.5, 280.0, 267.4, 277.4, 284.6 |
| Multi-threaded | 77.6 | 2.4x | 79.4, 76.6, 82.3, 77.6, 75.6 |
| Cache tiling | 196.6 | 0.9x | 193.9, 201.5, 203.4, 186.4, 196.6 |
| CUDA | 15.7 | 11.7x | 16.9, 15.3, 16.0, 15.7, 15.5 |
| CUDA, pinned memory | 25.8 | 7.1x | 29.5, 25.5, 29.8, 25.8, 24.7 |
| CUDA, batch of 10 | 22.6 | 8.2x | 22.6, 22.7, 22.3, 27.0, 22.2 |

### test2.png, 3000×2000

| Version | Median | Speedup | Runs |
|---|---|---|---|
| Plain C++ | 140.1 | 1.0x | 142.1, 140.1, 140.1, 140.0, 136.9 |
| AVX2 | 202.0 | 0.7x | 202.0, 195.7, 203.1, 202.9, 193.2 |
| Multi-threaded | 56.4 | 2.5x | 56.4, 57.5, 54.8, 56.4, 60.6 |
| Cache tiling | 136.9 | 1.0x | 141.1, 142.8, 136.9, 128.9, 136.6 |
| CUDA | 10.6 | 13.2x | 10.6, 10.7, 10.4, 10.4, 11.3 |
| CUDA, pinned memory | 18.0 | 7.8x | 17.6, 18.0, 18.0, 17.9, 18.8 |
| CUDA, batch of 10 | 15.8 | 8.9x | 15.5, 16.0, 15.8, 15.9, 15.6 |

### Scheduler

One start per image. The scheduler averages 3 blurs on each side.

| Image | Multi-threaded CPU | CUDA | Choice |
|---|---|---|---|
| 3840×2160 | 72.3 | 14.4 | GPU, 5.0x faster |
| 3000×2000 | 53.4 | 11.7 | GPU, 4.6x faster |

## Output check

Each output was compared with the plain C++ one, pixel by pixel. Multi-threading and cache tiling match
exactly. AVX2 and the CUDA versions differ by one gray level on at most 0.002% of pixels.

## Why the older numbers were replaced

Earlier versions of this file reported up to 168x for CUDA and 5.2x for AVX2. Three things were wrong:

- **No compiler optimization.** The build set no build type, so every CPU version except AVX2 was compiled without `-O3`. Built that way, plain C++ takes about 1,490 ms on the 4K image instead of 184.
- **Mixed baselines.** Some speedups used a baseline from another session, not the one in the table.
- **An unstable clock.** The programs used the system clock, which can jump by seconds on WSL2. They now use `steady_clock`.
