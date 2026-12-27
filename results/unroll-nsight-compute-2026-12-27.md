# Nsight Compute: refined float4 unrolling

## Setup

Full Nsight Compute profiles of one launch at 32,768 particles and 512 threads per block on the RTX 3050 Laptop GPU (SM 8.6). Each explicit unroll factor is compared to the automatic-unroll refined float4 baseline. The four reports all show an SM frequency of 1.69 GHz and DRAM frequency of 5.99 GHz. The measurements below are from the supplied comparison screenshots.

| Metric | Automatic | Unroll 2 | Unroll 4 | Unroll 8 |
|---|---:|---:|---:|---:|
| Duration (ms) | 9.00 | 10.12 | 8.98 | 8.84 |
| Duration change | — | +12.44% | -0.29% | -1.76% |
| Elapsed cycles | 15,257,141 | 17,155,128 | 15,213,603 | 14,988,970 |
| Executed instructions | 806,226,946 | 873,342,978 | 806,226,946 | 772,712,450 |
| Branch instructions | 8,437,762 | 16,840,706 | 8,437,762 | 4,247,554 |
| SM throughput (%) | 82.75 | 79.52 | 82.93 | 80.53 |
| Memory throughput utilization (%) | 56.23 | 51.19 | 56.35 | 55.97 |
| DRAM throughput (%) | 0.13 | 0.10 | 0.12 | 0.12 |
| Registers/thread | 40 | 37 | 40 | 40 |
| Theoretical occupancy (%) | 100 | 100 | 100 | 100 |
| Achieved occupancy (%) | 76.99 | 78.21 | 76.99 | 78.73 |
| Eligible warps per scheduler | 5.15 | 4.37 | 5.15 | 4.70 |
| Cycles without eligible warp (%) | 15.97 | 20.22 | 15.97 | 18.89 |
| L1/TEX hit rate (%) | 99.31 | 99.66 | 99.31 | 98.74 |
| Local/shared spilling requests | 0 | 0 | 0 | 0 |

## Interpretation

- Factor 2 increases executed instructions by 8.32% and branch instructions by 99.59%. It also reduces eligible warps per scheduler, and takes 12.44% longer.
- Factor 4 has identical executed and branch instruction counts and the same register use and occupancy as the automatic baseline. This agrees with the [embedded disassembly](unroll-benchmark-2026-12-27.md), which showed that the baseline compiler already unrolled its loop by four.
- Factor 8 cuts branch instructions by 49.66% and executed instructions by 4.16%, with a 1.76% profiled duration reduction. Scheduler readiness is lower than in the baseline, and cycles without an eligible warp rise to 18.89%. The two repeated CUDA-event sweeps did not establish a meaningful 32K runtime gain.
- Factor 8 uses 40 registers per thread on the actual SM 8.6 GPU, matching factor 4. The higher register count seen in the embedded SM 7.5 cubin does not carry over to this runtime profile. No spilling occurred and theoretical occupancy remained 100%.
- All variants remain compute-dominated in the Speed of Light analysis. FMA is the highest utilized compute pipeline, while DRAM throughput is negligible. The next experiment will use independent accumulation chains to expose additional instruction-level parallelism, benchmark them against the existing single-accumulator kernels, and check the changed floating-point summation order against the CPU reference.

## Reproduce

```powershell
foreach ($factor in 2,4,8) {
    ncu --set full --launch-count 1 --export "build/float4-unroll-$factor-32k" .\build\cmake-release\nbody.exe "--float4-unroll$factor" 32768 3 512
}
```
