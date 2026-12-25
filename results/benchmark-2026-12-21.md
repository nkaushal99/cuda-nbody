# CPU, Naive GPU, and Tiled GPU Baseline

Date: 2026-12-21

## Environment

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- Driver: 621.47
- CUDA: 13.5.37
- Build command: `nvcc -O3 -std=c++17 -Iinclude src\main.cpp src\cpu_reference.cpp src\benchmark.cpp src\gpu_naive.cu src\validation.cpp`
- Block size: 256 threads
- Method: one warm-up run, then the median of three timed runs. CPU values time the timestep loop. GPU values are CUDA-event kernel times and exclude host-device copies.

GPU temperature was 60.19 C immediately after measurement. The observed graphics clock then was 210 MHz; laptop GPU clocks are dynamic, so treat this as a local baseline rather than a universal performance claim.

## One timestep

| Particles | CPU ms | Naive GPU ms | Tiled GPU ms | Naive speedup | Tiled speedup | Tiled vs naive |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2.437 | 0.230 | 0.151 | 10.58x | 16.19x | 1.53x |
| 4,096 | 36.904 | 0.833 | 0.622 | 44.29x | 59.32x | 1.34x |
| 16,384 | 595.293 | 3.909 | 4.292 | 152.29x | 138.69x | 0.91x |
| 32,768 | 2383.899 | 86.225 | 15.636 | 27.65x | 152.46x | 5.51x |

## Three timesteps

| Particles | CPU ms | Naive GPU ms | Tiled GPU ms | Naive speedup | Tiled speedup | Tiled vs naive |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 6.926 | 0.568 | 0.445 | 12.19x | 15.55x | 1.28x |
| 4,096 | 117.531 | 2.486 | 1.846 | 47.27x | 63.66x | 1.35x |
| 16,384 | 1805.019 | 55.090 | 12.690 | 32.77x | 142.24x | 4.34x |
| 32,768 | 7513.654 | 50.629 | 40.896 | 148.41x | 183.73x | 1.24x |

## High-repetition GPU-only check (authoritative tiled comparison)

The earlier tables use three timing samples and are retained as the initial baseline. Because their 16K/32K tiled speedups were inconsistent, this GPU-only check uses 21 timed samples after one warm-up and reports the full timing range. CPU timing is deliberately omitted here.

The GPU was at 55.16 C, 3.46 W, and 210 MHz before the run. Immediately after it was at 66.47 C, 88.81 W, 1942 MHz graphics, and 6001 MHz memory. This confirms the GPU moved from an idle to a boosted power state during measurement.

| Particles | Steps | Naive min / median / max ms | Tiled min / median / max ms | Tiled vs naive |
|---:|---:|---:|---:|---:|
| 16,384 | 3 | 10.044 / 11.529 / 11.609 | 10.980 / 11.003 / 11.067 | 1.05x |
| 32,768 | 3 | 44.117 / 44.301 / 44.454 | 40.796 / 40.853 / 41.123 | 1.08x |

## Interpretation

The CPU time rises roughly quadratically with particle count, as expected from the all-pairs calculation. The 21-sample GPU-only check supersedes the initial three-sample interpretation for tiled-versus-naive speedup: tiling produced a stable but modest 1.05x improvement at 16K and 1.08x at 32K. The subsequent [Nsight Compute profiling comparison](nsight-compute-2026-12-25.md) shows near-100% naive L1/TEX hit rates and approximately 14% higher instruction counts with tiling, supporting the hypothesis that cache reuse and extra tile-management work limit runtime improvements.
