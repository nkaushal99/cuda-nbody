# Nsight Compute: refined reciprocal square root

## Setup

Full Nsight Compute reports for one kernel launch at 16,384 and 32,768 particles, 256 threads per block, on the RTX 3050 Laptop GPU. All eight original/refined report results show the same 1.69 GHz SM and 5.99 GHz DRAM frequency. The comparisons below use the supplied report screenshots. Baseline values inferred from displayed relative changes are approximate.

## Original versus refined

| Metric | Naive 16K | Tiled 16K | Naive 32K | Tiled 32K |
|---|---:|---:|---:|---:|
| Original duration (ms) | 3.83 | 4.20 | 15.44 | 15.55 |
| Refined duration (ms) | 2.77 | 3.14 | 10.70 | 11.60 |
| Duration change | -27.85% | -25.07% | -30.72% | -25.39% |
| Executed instruction change | -30.46% | -26.14% | -30.46% | -26.14% |
| Branch instruction change | -94.39% | -65.11% | -94.42% | -65.12% |
| Memory throughput utilization change | +38.41% | +33.43% | +43.60% | +34.06% |
| Achieved occupancy change | -21.94% | -7.71% | -6.26% | -2.07% |

## Refined naive versus refined tiled

| Metric | Naive 16K | Tiled 16K | Naive 32K | Tiled 32K |
|---|---:|---:|---:|---:|
| Duration (ms) | 2.77 | 3.14 | 10.70 | 11.60 |
| SM throughput (%) | 73.41 | 78.11 | 75.98 | 84.68 |
| Memory throughput utilization (%) | 67.11 | 30.22 | 69.46 | 32.76 |
| DRAM throughput (%) | 0.15 | 0.13 | 0.08 | 0.08 |
| L1/TEX hit rate (%) | 99.49 | 85.34 | 99.38 | 83.84 |
| L2 hit rate (%) | 97.35 | 98.38 | 99.32 | 99.29 |
| Achieved occupancy (%) | 48.64 | 49.89 | 73.26 | 74.17 |
| Eligible warps per scheduler | 2.95 | 2.63 | 4.60 | 4.62 |
| Executed instructions | 220,689,410 | 266,413,568 | 881,780,738 | 1,065,569,280 |
| Registers per thread | 39 | 37 | 39 | 37 |
| Excessive theoretical global sectors | 50,518,016 (45%) | 4,055,040 (83%) | 201,699,328 (44%) | 15,974,400 (83%) |

The refined tiled kernel takes 13.65% longer at 16K and 8.44% longer at 32K than the refined naive kernel. It executes roughly 21% more instructions at both counts. The excessive-sector percentages refer to each kernel's own total sector count.

## Interpretation

- Replacing precise square root/division with refined reciprocal square root materially reduced executed instructions and kernel duration. The [CUDA-event experiment](rsqrt-benchmark-2026-12-25.md) also measured speedups while retaining the established numerical tolerance.
- Nsight classifies the refined naive profiles as balanced compute/memory. Memory throughput utilization is now 67–69%, compared with about 48% in the original naive profiles. DRAM throughput remains low, and L1 hit rates remain above 99%; this points toward cache/load-store processing pressure rather than saturated external memory bandwidth.
- The refined tiled profiles still show substantially higher compute than memory throughput. Their lower memory utilization comes with higher instruction counts and longer duration.
- Nsight flags uncoalesced accesses in the refined naive kernel, with only 4 useful bytes per 32-byte sector per thread for global loads. Its reported estimated local speedups are hypotheses and must be tested against actual kernel times.
- The next experiment is to compare position/velocity float4 and scalar SoA layouts on the refined naive implementation, keeping the arithmetic, double buffering and launch geometry fixed.

## Reproduce

```powershell
ncu --set full --launch-count 1 --export build/naive-refined-16k .\build\cmake-release\nbody.exe --gpu-rsqrt-refined 16384 3 256
ncu --set full --launch-count 1 --export build/tiled-refined-16k .\build\cmake-release\nbody.exe --tiled-rsqrt-refined 16384 3 256
ncu --set full --launch-count 1 --export build/naive-refined-32k .\build\cmake-release\nbody.exe --gpu-rsqrt-refined 32768 3 256
ncu --set full --launch-count 1 --export build/tiled-refined-32k .\build\cmake-release\nbody.exe --tiled-rsqrt-refined 32768 3 256
```
