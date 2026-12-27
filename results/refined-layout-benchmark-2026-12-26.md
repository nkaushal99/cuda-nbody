# Refined naive particle-layout experiment

## Configuration

- NVIDIA GeForce RTX 3050 Laptop GPU, driver 621.47, CUDA 13.5.37.
- CMake Release build, 256 threads per block, three timesteps.
- One warm-up per variant and count, then 21 timed samples with rotating variant order across all eight implementations.
- CUDA-event kernel timings exclude allocations, host layout conversion and transfers.
- GPU state before: 56.22 C, 3.42 W, 210 MHz graphics, 405 MHz memory. Immediately after: 69.00 C, 79.73 W, 1830 MHz graphics, 6001 MHz memory.

The two layout variants use the refined reciprocal-square-root naive kernel's interaction order, physics, precision and double buffering. Each thread reads other particles' positions directly from global memory. Positions and velocities use two float4 planes or six scalar SoA planes. Each plane is padded to a multiple of 32 elements for alignment at arbitrary particle counts. At the benchmark sizes, storage is 32 bytes per particle for float4 and 24 bytes per particle for both AoS and SoA, per buffer.

```powershell
.\build\cmake-release\nbody.exe --compare-layouts 3 21 256
```

## Validation

Both new variants returned identical maximum absolute component errors (at displayed precision) against the CPU reference. All passed the existing 0.001 threshold.

| Particles | Steps | Block | Position error | Velocity error |
|---:|---:|---:|---:|---:|
| 1 | 5 | 256 | 0 | 0 |
| 100 | 1 | 64 | 5.96046e-08 | 3.57628e-07 |
| 256 | 5 | 256 | 1.10865e-05 | 0.000513077 |
| 257 | 2 | 128 | 5.96046e-08 | 7.62939e-06 |
| 1024 | 1 | 256 | 5.96046e-08 | 4.76837e-06 |
| 16384 | 1 | 256 | 5.96046e-07 | 6.29425e-05 |
| 32768 | 1 | 256 | 1.2517e-06 | 0.00012207 |

The 257-particle check covers a partial launch block and padded planes. The original CPU CTest suite passed 2/2 tests.

## Median kernel time (ms for three timesteps)

| Particles | Naive | Tiled | Naive raw rsqrt | Tiled raw rsqrt | Refined naive AoS | Refined tiled AoS | Refined naive float4 | Refined naive SoA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.568 | 0.446 | 0.227 | 0.270 | 0.244 | 0.276 | 0.269 | 0.202 |
| 4096 | 2.419 | 1.785 | 0.973 | 1.086 | 1.024 | 1.106 | 1.151 | 0.824 |
| 16384 | 10.193 | 11.253 | 6.857 | 7.270 | 7.426 | 8.413 | 7.292 | 6.972 |
| 32768 | 46.780 | 42.006 | 26.965 | 26.964 | 28.739 | 32.249 | 25.304 | 28.437 |

The raw rsqrt variants are included for timing context. They failed the established five-step test in the [previous experiment](rsqrt-benchmark-2026-12-25.md).

## Measured ranges of the comparable refined naive layouts (min–max ms)

| Particles | AoS | float4 | SoA |
|---:|---:|---:|---:|
| 1024 | 0.243–0.339 | 0.269–0.323 | 0.201–0.251 |
| 4096 | 0.890–1.099 | 1.001–1.217 | 0.716–0.945 |
| 16384 | 7.339–7.536 | 7.193–7.655 | 6.883–7.057 |
| 32768 | 28.490–29.335 | 24.941–26.124 | 27.821–28.899 |

## Speedup versus refined naive AoS

| Particles | float4 | SoA |
|---:|---:|---:|
| 1024 | 0.905x | 1.208x |
| 4096 | 0.890x | 1.244x |
| 16384 | 1.018x | 1.065x |
| 32768 | 1.136x | 1.011x |

## Interpretation

- SoA is the fastest validated implementation at 1K, 4K and 16K. At 16K the observed range does not overlap the refined AoS range.
- At 32K, float4 is the fastest measured implementation, reducing median duration by 12% relative to refined AoS, with non-overlapping ranges. It is 1.85x faster than the original naive kernel. SoA's 32K range overlaps the refined AoS range.
- The earlier [refined-kernel profiles](rsqrt-nsight-compute-2026-12-26.md) motivated this experiment. The next controlled profiles should examine the change in global sectors, load/store instruction counts, cache utilization and compute utilization. The measurements establish a runtime improvement for the winning layouts at the respective sizes; the exact hardware cause requires profiler evidence.

## Reproduce

```powershell
.\build\cmake-release\nbody.exe --float4-refined 32768 3 256
.\build\cmake-release\nbody.exe --soa-refined 16384 3 256
.\build\cmake-release\nbody.exe --validate-float4-refined
.\build\cmake-release\nbody.exe --validate-soa-refined
.\build\cmake-release\nbody.exe --compare-layouts 3 21 256
```
