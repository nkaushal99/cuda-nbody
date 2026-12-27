# Nsight Compute: block-size tuning

## Setup

Six supplied Full-metric profile comparisons at 16,384 and 32,768 particles on the RTX 3050 Laptop GPU. Each compares one launch of the refined naive AoS, float4 or SoA kernel using 512 threads per block with the corresponding 256-thread report.

All 512-thread results report 1.69 GHz SM and 5.99 GHz DRAM frequency. The 256-thread AoS reports have the same frequencies, while the float4 and SoA baselines have SM frequencies of 1.62–1.65 GHz and DRAM frequency of 5.50 GHz. Elapsed cycles are included to assess improvements alongside duration.

## 16,384 particles

| Metric (256 → 512 threads) | Refined AoS | Refined float4 | Refined SoA |
|---|---:|---:|---:|
| Duration (ms) | 2.77 → 2.71 | 2.79 → 2.34 | 2.69 → 2.45 |
| Duration change | -2.19% | -16.20% | -8.83% |
| Elapsed cycles | 4,688,499 → 4,585,677 | 4,606,154 → 3,964,174 | 4,403,935 → 4,154,587 |
| Cycle change | -2.19% | -13.94% | -5.66% |
| SM throughput (%) | 73.41 → 75.01 | 68.46 → 79.58 | 80.73 → 85.38 |
| Memory throughput utilization (%) | 67.11 → 68.57 | 46.94 → 54.09 | 71.74 → 75.88 |
| Achieved occupancy (%) | 48.64 → 51.82 | 46.99 → 54.41 | 48.03 → 51.39 |
| Eligible warps per scheduler | 2.95 → 3.25 | 2.64 → 3.16 | 3.41 → 3.86 |
| Cycles without eligible warp (%) | 25.76 → 23.47 | 29.51 → 19.15 | 18.98 → 14.02 |
| Executed instructions | 220,689,410 | 201,786,882 | 227,018,754 |
| Registers per thread | 39 | 40 | 40 |

## 32,768 particles

| Metric (256 → 512 threads) | Refined AoS | Refined float4 | Refined SoA |
|---|---:|---:|---:|
| Duration (ms) | 10.70 → 10.48 | 9.71 → 9.00 | 10.57 → 9.62 |
| Duration change | -2.02% | -7.26% | -8.96% |
| Elapsed cycles | 18,135,568 → 17,768,640 | 15,766,456 → 15,257,141 | 17,245,169 → 16,308,435 |
| Cycle change | -2.02% | -3.23% | -5.43% |
| SM throughput (%) | 75.98 → 77.65 | 79.91 → 82.75 | 82.10 → 86.90 |
| Memory throughput utilization (%) | 69.46 → 70.99 | 54.98 → 56.23 | 72.97 → 77.24 |
| Achieved occupancy (%) | 73.26 → 76.20 | 73.72 → 76.99 | 72.76 → 76.21 |
| Eligible warps per scheduler | 4.60 → 5.07 | 4.61 → 5.15 | 5.43 → 6.11 |
| Cycles without eligible warp (%) | 23.51 → 21.44 | 19.53 → 15.97 | 17.52 → 12.93 |
| Executed instructions | 881,780,738 | 806,226,946 | 907,022,338 |
| Registers per thread | 39 | 40 | 40 |

## Interpretation

- Executed instructions, register count and excessive theoretical global-sector counts remain unchanged for each corresponding kernel. All six profiles show higher achieved occupancy, more eligible warps and fewer cycles with no eligible warp at 512 threads.
- The 16K float4 kernel has the greatest cycle reduction (13.94%) and the largest occupancy increase (46.99% to 54.41%). At 32K float4 remains the fastest despite its smaller improvement in elapsed cycles.
- The theoretical occupancy remains 100%. At 256 threads each SM can support six blocks of eight warps, and at 512 threads three blocks of sixteen warps. The total theoretical resident warps per SM and reported waves per SM remain unchanged: 0.67 at 16K and 1.33 at 32K. The 32K partial final wave remains, with 16 blocks at 512 rather than 32 at 256.
- At 512 threads, float4 shows higher compute utilization than memory utilization (79.58% versus 54.09% at 16K and 82.75% versus 56.23% at 32K). The 32K report identifies the FMA pipeline as the highest-utilized compute pipeline (62.1% of elapsed cycles). DRAM throughput is low (0.08–0.22% across the six profiles).
- These results support improved scheduler readiness as one contributor to runtime reduction. The [two repeated CUDA-event sweeps](block-size-benchmark-2026-12-27.md) also confirm that float4 at 512 threads is the fastest tested configuration at both sizes.

The next compute experiment is unrolling the source-particle loop at factors 2, 4 and 8 while preserving the force expression and single accumulator per coordinate. Independent accumulators will be investigated separately.

## Reproduce

```powershell
foreach ($count in 16384,32768) {
    ncu --set full --launch-count 1 --export "build/aos-$count-512" .\build\cmake-release\nbody.exe --gpu-rsqrt-refined $count 3 512
    ncu --set full --launch-count 1 --export "build/float4-$count-512" .\build\cmake-release\nbody.exe --float4-refined $count 3 512
    ncu --set full --launch-count 1 --export "build/soa-$count-512" .\build\cmake-release\nbody.exe --soa-refined $count 3 512
}
```
