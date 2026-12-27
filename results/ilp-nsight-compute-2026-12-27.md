# Nsight Compute: independent-accumulator ILP

## Setup

Full profiles of one launch at 32,768 particles with 512 threads per block on the RTX 3050 Laptop GPU (SM 8.6). The supplied comparisons use the automatic-unroll refined float4 baseline and each corresponding single-accumulator unroll factor. All reports recorded 1.69 GHz SM and 5.99 GHz DRAM frequencies. The sixth screenshot repeats the ILP4/automatic comparison. The ILP8/automatic duration change is calculated from the supplied cycle counts rather than a separate screenshot.

## Comparison with matching unroll factors

| Metric (single accumulator → ILP) | Factor 2 | Factor 4 | Factor 8 |
|---|---:|---:|---:|
| Duration (ms) | 10.12 → 9.47 | 8.98 → 9.30 | 8.84 → 9.20 |
| Duration change | -6.39% | +3.62% | +4.00% |
| Elapsed cycles | 17,155,128 → 16,059,227 | 15,213,603 → 15,764,424 | 14,988,970 → 15,585,591 |
| Executed instruction change | -1.92% | -1.05% | -0.56% |
| Register count/thread | 37 → 40 | 40 → 48 | 40 → 56 |
| Theoretical occupancy (%) | 100 → 100 | 100 → 66.67 | 100 → 66.67 |
| Achieved occupancy (%) | 78.21 → 78.93 | 76.99 → 63.22 | 78.73 → 65.62 |
| Eligible warps per scheduler | 4.37 → 4.33 | 5.15 → 2.86 | 4.70 → 2.70 |
| Executed IPC | 3.18 → 3.33 | 3.32 → 3.12 | 3.22 → 3.08 |

## Comparison with automatic-unroll float4

| Metric | Automatic | ILP2 | ILP4 | ILP8 |
|---|---:|---:|---:|---:|
| Duration (ms) | 9.00 | 9.47 | 9.30 | 9.20 |
| Elapsed cycles | 15,257,141 | 16,059,227 | 15,764,424 | 15,585,591 |
| Cycle change | — | +5.26% | +3.32% | +2.15% |
| Registers per thread | 40 | 40 | 48 | 56 |
| Register-limited blocks per SM | 3 | 3 | 2 | 2 |
| Theoretical occupancy (%) | 100 | 100 | 66.67 | 66.67 |
| Achieved occupancy (%) | 76.99 | 78.93 | 63.22 | 65.62 |
| Eligible warps per scheduler | 5.15 | 4.33 | 2.86 | 2.70 |
| No eligible warp (%) | 15.97 | 16.32 | 21.80 | 22.51 |
| Executed IPC | 3.31 | 3.33 | 3.12 | 3.08 |
| Executed instructions | 806,226,946 | 856,550,400 | 797,768,704 | 768,372,736 |
| Branch instructions | 8,437,762 | 16,839,680 | 8,436,736 | 4,250,624 |
| SM throughput (%) | 82.75 | 83.29 | 78.11 | 77.04 |
| Memory throughput utilization (%) | 56.23 | 54.85 | 54.49 | 53.83 |
| DRAM throughput (%) | 0.13 | 0.12 | 0.12 | 0.12 |
| Waves per SM | 1.33 | 1.33 | 2.00 | 2.00 |
| Local/shared spilling requests | 0 | 0 | 0 | 0 |

The ILP4 and ILP8 reports display L2 hit rates of 104.93% and 108.36%, respectively. These anomalous values are omitted from comparisons of cache efficiency.

## Interpretation

- ILP2 is faster than its matching unroll-2 kernel, but has more executed instructions and takes 5.26% more cycles than the automatic kernel.
- ILP4 and ILP8 execute fewer instructions than the automatic kernel, yet consume more registers. At 512 threads per block, the register limit reduces maximum resident blocks per SM from three to two, lowering theoretical occupancy from 100% to 66.67%.
- Fewer eligible warps and more cycles with no eligible warp coincide with the occupancy reduction. This supports a register-residency and latency-hiding trade-off. No spilling was reported.
- Compute utilization remains higher than memory utilization and external DRAM throughput remains low. The [repeated ILP benchmarks](ilp-benchmark-2026-12-27.md) agree that there is no meaningful 32K improvement at 512 threads.
- The targeted next experiment is 128, 256 and 512 threads per block for ILP4/ILP8 at 32K. Smaller blocks may alter register-limited residency and scheduler readiness.
- The separate numerical accuracy limitations documented in the ILP benchmark remain unresolved. The profiling measurements do not establish numerical correctness.
