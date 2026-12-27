# Nsight Compute: refined naive memory layouts

## Setup

Full profiles of one kernel launch with 256 threads per block on the RTX 3050 Laptop GPU. The refined naive AoS kernel is the reference. The 16K tests launch 64 blocks and the 32K tests launch 128 blocks across 16 SMs.

The original AoS reports recorded 1.69 GHz SM and 5.99 GHz DRAM frequencies. The layout reports recorded approximately 1.62–1.65 GHz SM and 5.50 GHz DRAM. Elapsed cycles are useful alongside duration because frequencies differ. All metrics below come from the six supplied comparison screenshots.

## 16,384 particles

| Metric | Refined AoS | Refined float4 | Refined SoA |
|---|---:|---:|---:|
| Duration (ms) | 2.77 | 2.79 | 2.69 |
| Elapsed cycles | 4,688,499 | 4,606,154 | 4,403,935 |
| SM throughput (%) | 73.41 | 68.46 | 80.73 |
| Memory throughput utilization (%) | 67.11 | 46.94 | 71.74 |
| Memory pipelines busy (%) | 67.11 | 28.32 | 71.74 |
| DRAM throughput (%) | 0.15 | 0.13 | 0.16 |
| L1/TEX hit rate (%) | 99.49 | 99.08 | 99.62 |
| L2 hit rate (%) | 97.35 | 95.01 | 96.04 |
| Achieved occupancy (%) | 48.64 | 46.99 | 48.03 |
| Eligible warps per scheduler | 2.95 | 2.64 | 3.41 |
| Cycles without eligible warp (%) | 25.76 | 29.51 | 18.98 |
| Executed instructions | 220,689,410 | 201,786,882 | 227,018,754 |
| Registers per thread | 39 | 40 | 40 |
| Excessive theoretical global sectors | 50,518,016 (45%) | 6,144 (~0%) | 6,297,600 (9%) |

Compared with refined AoS, float4 executes 8.57% fewer instructions and 1.76% fewer cycles, while SoA executes 2.87% more instructions and 6.07% fewer cycles. SoA has more eligible warps per scheduler and fewer cycles with no eligible warp. Its duration is 3.67% lower than float4.

## 32,768 particles

| Metric | Refined AoS | Refined float4 | Refined SoA |
|---|---:|---:|---:|
| Duration (ms) | 10.70 | 9.71 | 10.57 |
| Elapsed cycles | 18,135,568 | 15,766,456 | 17,245,169 |
| SM throughput (%) | 75.98 | 79.91 | 82.10 |
| Memory throughput utilization (%) | 69.46 | 54.98 | 72.97 |
| Memory pipelines busy (%) | 69.46 | 33.69 | 72.97 |
| DRAM throughput (%) | 0.08 | 0.10 | 0.11 |
| L1/TEX hit rate (%) | 99.38 | 98.79 | 99.46 |
| L2 hit rate (%) | 99.32 | 98.08 | 97.52 |
| Achieved occupancy (%) | 73.26 | 73.72 | 72.76 |
| Eligible warps per scheduler | 4.60 | 4.61 | 5.43 |
| Cycles without eligible warp (%) | 23.51 | 19.53 | 17.52 |
| Executed instructions | 881,780,738 | 806,226,946 | 907,022,338 |
| Registers per thread | 39 | 40 | 40 |
| Excessive theoretical global sectors | 201,699,328 (44%) | 12,288 (~0%) | 25,178,112 (9%) |

At 32K float4 reduces duration by 9.28% and elapsed cycles by 13.06% relative to AoS. SoA reduces duration by 1.23% and elapsed cycles by 4.91%. SoA takes 8.88% longer than float4 and executes 12.50% more instructions.

## Interpretation

- Both separated layouts greatly reduce excessive theoretical sectors. Percentages are relative to each variant's own sector total. The figure is practically zero for float4, although the absolute count is nonzero.
- The float4 layout has lower instruction counts and much lower memory-pipeline utilization. The 32K profile is consistent with a shift toward compute-dominated execution.
- SoA improves scheduler readiness at both sizes, despite issuing more instructions. At 16K this corresponds to fewer cycles and lower duration than float4. At 32K float4's instruction reduction corresponds to the faster execution.
- L1 hit rates remain near 99% and DRAM utilization remains below 0.2%. These observations point toward on-chip instruction and cache processing rather than external memory bandwidth saturation.
- At 16K, all three variants achieve approximately 47–49% occupancy. At 32K they achieve approximately 73% occupancy, and the launch reports 1.33 waves per SM with a partial final wave of 32 blocks. These observations motivate block-size tuning. The profiler's estimated speedups are diagnostic estimates and require benchmark verification.

The [21-sample layout benchmark](refined-layout-benchmark-2026-12-26.md) confirms the ranking at 16K and 32K. The CUDA-event benchmark totals three timesteps, while the profiles measure one launch.

## Reproduce

```powershell
ncu --set full --launch-count 1 --export build/float4-refined-16k .\build\cmake-release\nbody.exe --float4-refined 16384 3 256
ncu --set full --launch-count 1 --export build/soa-refined-16k .\build\cmake-release\nbody.exe --soa-refined 16384 3 256
ncu --set full --launch-count 1 --export build/float4-refined-32k .\build\cmake-release\nbody.exe --float4-refined 32768 3 256
ncu --set full --launch-count 1 --export build/soa-refined-32k .\build\cmake-release\nbody.exe --soa-refined 32768 3 256
```
