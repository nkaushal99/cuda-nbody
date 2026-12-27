# Refined float4 loop-unrolling experiment

## Configuration

- NVIDIA GeForce RTX 3050 Laptop GPU, driver 621.47, CUDA 13.5.37, CMake Release.
- The existing refined float4 kernel uses compiler-selected unrolling. Explicit variants use `#pragma unroll 2`, `4` or `8` via a compile-time template parameter.
- All four float4 variants use one accumulator per coordinate, the same ordered interaction loop, refined reciprocal square root, particle storage and double buffering.
- Three timesteps, 512 threads per block, one warm-up and 22 timed runs per kernel/size (two complete rotations of the 11 variants). CUDA-event times exclude allocations, transfers and host layout conversion.
- Sweep 1 GPU state before/after: 54.50/67.50 C, 6.39/79.51 W, 570/1822 MHz graphics, 810/6001 MHz memory.
- Sweep 2 GPU state before/after: 57.78/69.69 C, 4.11/79.61 W, 210/1800 MHz graphics, 405/6001 MHz memory.

The build retains `CMAKE_CUDA_ARCHITECTURES=75` for comparison with the earlier experiments. The executable contains both SM 7.5 machine code and PTX, which is compiled for the RTX 3050's SM 8.6 architecture by the driver.

## Compiler evidence

`cuobjdump --dump-sass` confirmed the following number of reciprocal-square-root instructions within the embedded SM 7.5 main loop bodies (tail paths are separate):

| Variant | MUFU.RSQ instructions | Embedded registers/thread |
|---|---:|---:|
| Automatic baseline | 4 | 47 |
| Explicit factor 2 | 2 | 36 |
| Explicit factor 4 | 4 | 47 |
| Explicit factor 8 | 8 | 59 |

The automatic and explicit factor-4 bodies have matching loop branch addresses and instruction counts for these inspected loops. The register counts come from `cuobjdump --dump-resource-usage` on SM 7.5 code. Nsight Compute must confirm actual resource usage and scheduling on the RTX 3050.

## CPU-reference validation

All 21 explicit-variant tests passed the existing absolute component tolerance of 0.001. Each factor returned the same maximum errors at the displayed precision.

| Particles | Steps | Block | Max position error | Max velocity error |
|---:|---:|---:|---:|---:|
| 1 | 5 | 64 | 0 | 0 |
| 7 | 3 | 64 | 5.96046e-08 | 1.87196e-07 |
| 256 | 5 | 512 | 1.10865e-05 | 0.000513077 |
| 257 | 2 | 128 | 5.96046e-08 | 7.62939e-06 |
| 1024 | 1 | 256 | 5.96046e-08 | 4.76837e-06 |
| 16384 | 1 | 512 | 5.96046e-07 | 6.29425e-05 |
| 32768 | 1 | 512 | 1.2517e-06 | 0.00012207 |

The 1, 7 and 257 particle cases exercise short loops, unroll remainder paths and partial blocks. CTest passed 2/2 tests.

## Median times (ms, sweep 1 / sweep 2)

| Kernel | 1K | 4K | 16K | 32K |
|---|---:|---:|---:|---:|
| Original naive | 0.555 / 0.556 | 2.200 / 2.192 | 11.351 / 9.849 | 56.651 / 42.918 |
| Original tiled | 0.497 / 0.516 | 1.725 / 1.755 | 11.114 / 10.689 | 41.321 / 41.178 |
| Naive raw rsqrt | 0.237 / 0.239 | 0.918 / 0.904 | 6.692 / 6.494 | 26.705 / 25.328 |
| Tiled raw rsqrt | 0.307 / 0.347 | 1.067 / 1.087 | 7.042 / 6.837 | 27.260 / 26.208 |
| Refined naive AoS | 0.286 / 0.304 | 1.096 / 1.098 | 7.566 / 7.330 | 29.782 / 28.054 |
| Refined tiled AoS | 0.326 / 0.327 | 1.156 / 1.138 | 8.003 / 7.789 | 32.014 / 31.247 |
| Refined SoA | 0.257 / 0.276 | 0.914 / 0.926 | 6.810 / 6.604 | 28.147 / 26.764 |
| Refined float4 automatic | 0.279 / 0.279 | 1.069 / 1.100 | 6.582 / 6.297 | 26.120 / 24.621 |
| float4 unroll 2 | 0.316 / 0.318 | 1.294 / 1.323 | 6.996 / 6.549 | 31.630 / 28.375 |
| float4 unroll 4 | 0.279 / 0.280 | 1.058 / 1.098 | 6.564 / 6.332 | 26.052 / 24.963 |
| float4 unroll 8 | 0.254 / 0.255 | 1.034 / 1.018 | 6.461 / 6.275 | 25.910 / 24.826 |

All variants are run with the same block size to isolate the unroll change. The smaller sizes have different preferred block sizes in the [block-size benchmark](block-size-benchmark-2026-12-27.md). The raw rsqrt variants failed the established five-step validation in the [reciprocal-square-root experiment](rsqrt-benchmark-2026-12-25.md).

## Float4 timing ranges (min–max ms, sweep 1 / sweep 2)

| Particles | Automatic | Unroll 2 | Unroll 4 | Unroll 8 |
|---:|---:|---:|---:|---:|
| 1024 | 0.269–0.336 / 0.279–0.385 | 0.305–0.361 / 0.316–0.367 | 0.269–0.324 / 0.278–0.348 | 0.245–0.299 / 0.254–0.306 |
| 4096 | 1.054–1.353 / 1.056–1.288 | 1.268–1.860 / 1.272–1.514 | 1.052–1.264 / 1.056–1.278 | 0.972–1.442 / 0.974–1.189 |
| 16384 | 6.210–6.863 / 6.236–6.549 | 6.492–7.446 / 6.453–6.803 | 6.236–6.994 / 6.268–7.360 | 6.203–8.180 / 6.141–6.611 |
| 32768 | 25.123–28.121 / 24.127–25.567 | 29.869–33.256 / 27.376–29.156 | 24.827–27.344 / 24.543–25.517 | 24.892–28.204 / 24.196–25.769 |

## Interpretation

- Explicit factor 2 is slower than automatic unrolling at all four particle counts in both sweeps.
- Factor 4 closely matches automatic unrolling. The disassembly explains why: the compiler already generated a four-interaction main loop for the baseline.
- Factor 8 is slightly faster at 16K (1.019x and 1.004x). At 32K the two sweeps give 1.008x and 0.992x. The ranges overlap and the differences do not establish a repeatable, meaningful improvement at the larger counts.
- Factor 8 has better small-count medians than the automatic float4 kernel at the same 512-thread block size. Earlier block-size experiments show that 512 threads is not necessarily the best configuration at small counts.
- The automatic float4 kernel remains the large-count baseline pending runtime profiling. The larger unroll factor increases embedded register allocation, which may offset some benefit through reduced occupancy. The actual runtime register count and warp scheduling are the next metrics to collect.

## Reproduce

```powershell
.\build\cmake-release\nbody.exe --validate-float4-unroll2
.\build\cmake-release\nbody.exe --validate-float4-unroll4
.\build\cmake-release\nbody.exe --validate-float4-unroll8
.\build\cmake-release\nbody.exe --compare-unroll 3 22 512
```

Profile each factor at the same block size and compare with the original 512-thread float4 report at the respective particle count:

```powershell
foreach ($count in 16384,32768) {
    foreach ($factor in 2,4,8) {
        ncu --set full --launch-count 1 --export "build/float4-unroll-$factor-$count" .\build\cmake-release\nbody.exe "--float4-unroll$factor" $count 3 512
    }
}
```
