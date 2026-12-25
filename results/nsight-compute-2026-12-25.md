# Nsight Compute: Naive vs Shared-Memory Tiled GPU

## Configuration

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (compute capability 8.6, 16 SMs).
- Build: CMake Release, CUDA 13.5.37.
- Nsight Compute Full metric set, one profiled kernel launch per report.
- Both workloads use 256 threads per block. The 16K workload launches 64 blocks and the 32K workload launches 128 blocks.
- All four full profiles report an SM frequency of 1.69 GHz.
- Source: the four local Full-profile reports compared in the Nsight Compute UI. Naive is the baseline at each particle count. Baseline values below are reconstructed from displayed comparison percentages where necessary and are approximate.

Reproduce from an Administrator PowerShell after building with CMake:

```powershell
ncu --set full --launch-count 1 --export build/naive-16k .\build\cmake-release\nbody.exe --gpu 16384 3 256
ncu --set full --launch-count 1 --export build/tiled-16k .\build\cmake-release\nbody.exe --tiled 16384 3 256
ncu --set full --launch-count 1 --export build/naive-32k .\build\cmake-release\nbody.exe --gpu 32768 3 256
ncu --set full --launch-count 1 --export build/tiled-32k .\build\cmake-release\nbody.exe --tiled 32768 3 256
```

## 16,384 particles

| Metric | Naive | Tiled | Relative change |
|---|---:|---:|---:|
| Kernel duration | 3.83 ms | 4.20 ms | +9.44% |
| SM throughput | 76.27% | 79.26% | +3.92% |
| Memory throughput utilization | 48.49% | 22.65% | -53.29% |
| L1/TEX hit rate | 99.80% | 87.02% | -12.81% |
| L2 hit rate | 94.79% | 98.49% | +3.90% |
| Achieved occupancy | 62.31% | 54.05% | -13.25% |
| Executed instructions | ~317 million | 360.69 million | +13.66% |
| Branch instructions | ~37.8 million | 54.71 million | +44.59% |
| Warp cycles per issued instruction | 9.68 | 8.18 | -15.52% |
| Registers per thread | 38 | 39 | +2.63% |
| Dynamic shared memory per block | 0 | 6.14 KB | — |

## 32,768 particles

| Metric | Naive | Tiled | Relative change |
|---|---:|---:|---:|
| Kernel duration | 15.44 ms | 15.55 ms | +0.70% |
| SM throughput | 76.09% | 85.53% | +12.41% |
| Memory throughput utilization | 48.37% | 24.43% | -49.49% |
| L1/TEX hit rate | 99.59% | 84.16% | -15.49% |
| L2 hit rate | 98.54% | 98.80% | +0.26% |
| Achieved occupancy | 78.15% | 75.74% | -3.08% |
| Executed instructions | ~1.27 billion | 1.443 billion | +13.77% |
| Branch instructions | ~151.2 million | 218.79 million | +44.73% |
| Eligible warps per scheduler | 3.31 | 4.25 | +28.22% |
| Warp cycles per issued instruction | 12.25 | 10.63 | -13.24% |
| Registers per thread | 38 | 39 | +2.63% |
| Dynamic shared memory per block | 0 | 6.14 KB | — |

## Interpretation

- DRAM throughput stays below 0.11% of peak in these full profiles. The naive kernel has almost 100% L1/TEX hit rates at both sizes. Its repeated reads already benefit from cache reuse.
- Tiling lowers memory throughput utilization by around half, while the number of executed instructions increases by approximately 14%. The measured instruction and branch increases are consistent with the additional tile management, indexing and synchronization work.
- Compute and instruction issue utilization are substantially higher than memory utilization. The profiles support focusing on compute efficiency and access patterns, although they do not identify a single saturated arithmetic pipeline.
- At 32K, the tiled kernel has more eligible warps per scheduler and higher achieved occupancy than at 16K. Its runtime is within 1% of the naive kernel. The launch statistics also identify a partial wave of 32 blocks at 32K, motivating block-size tuning.
- Nsight reports 83% excessive theoretical global sectors for the tiled kernel at both counts: 4,055,040 at 16K and 15,974,400 at 32K. The global load and store analysis reports an average of 5.3 useful bytes per 32-byte sector per thread. These observations motivate investigation of the 24-byte array-of-structures particle layout.

The [21-sample CUDA-event benchmark](benchmark-2026-12-21.md) measured modest tiled speedups of 1.05x at 16K and 1.08x at 32K over three timesteps. These full profiles measure individual launches under Nsight Compute's profiling conditions. Together the results indicate that tiling has limited runtime benefit on this workload and GPU.

## Follow-up experiment

Evaluate separate aligned `float4` position and velocity arrays while preserving the original kernels for comparison. Validate against the CPU reference, measure repeated CUDA-event timings, and compare global sectors, instruction counts, occupancy and duration at 16K and 32K. Treat improved coalescing and runtime as hypotheses until measured.
