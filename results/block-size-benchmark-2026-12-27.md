# Refined naive block-size tuning

## Configuration

- NVIDIA GeForce RTX 3050 Laptop GPU, driver 621.47, CUDA 13.5.37, CMake Release build.
- Three refined naive layouts: AoS, float4 and scalar SoA.
- Block sizes: 64, 128, 256 and 512 threads. Particle counts: 1024, 4096, 16384 and 32768.
- Three timesteps, one warm-up per combination, 24 timed samples per combination. The order rotates over all 12 kernel/block combinations so each occupies each execution-order position twice.
- Two independent sweeps. CUDA-event kernel times exclude allocation and copies. CPU runs are used for validation.
- Sweep 1 GPU state before/after: 50.16/63.59 C, 3.34/79.63 W, 210/1837 MHz graphics and 405/6001 MHz memory.
- Sweep 2 GPU state before/after: 53.12/65.94 C, 3.41/78.52 W, 210/1897 MHz graphics and 405/6001 MHz memory.

## Validation

All 48 CPU-reference validation runs passed. Each of the 12 configurations was checked against the four workloads below. Maximum absolute errors were identical at displayed precision across every block size and layout. The tolerance remains 0.001.

| Particles | Steps | Max position error | Max velocity error |
|---:|---:|---:|---:|
| 256 | 5 | 1.10865e-05 | 0.000513077 |
| 257 | 2 | 5.96046e-08 | 7.62939e-06 |
| 16384 | 1 | 5.96046e-07 | 6.29425e-05 |
| 32768 | 1 | 1.2517e-06 | 0.00012207 |

The 257-particle workload exercises partial blocks and padding in the separated layouts. CTest also passed 2/2 tests.

## Sweep 1 (minimum / median / maximum ms)

| Particles | Kernel | 64 | 128 | 256 | 512 |
|---:|---|---:|---:|---:|---:|
| 1024 | AoS | 0.213 / 0.251 / 0.270 | 0.225 / 0.257 / 0.279 | 0.243 / 0.259 / 0.296 | 0.285 / 0.313 / 0.336 |
| 1024 | float4 | 0.281 / 0.315 / 0.336 | 0.253 / 0.298 / 0.328 | 0.252 / 0.305 / 0.353 | 0.260 / 0.294 / 0.338 |
| 1024 | SoA | 0.165 / 0.210 / 0.283 | 0.176 / 0.201 / 0.242 | 0.188 / 0.212 / 0.249 | 0.241 / 0.259 / 0.313 |
| 4096 | AoS | 0.812 / 0.861 / 0.946 | 0.819 / 0.880 / 0.932 | 0.884 / 0.937 / 1.015 | 1.038 / 1.118 / 1.179 |
| 4096 | float4 | 0.820 / 0.872 / 0.970 | 0.823 / 0.874 / 0.958 | 0.994 / 1.042 / 1.150 | 1.042 / 1.100 / 1.201 |
| 4096 | SoA | 0.652 / 0.702 / 0.760 | 0.656 / 0.704 / 0.766 | 0.709 / 0.769 / 0.877 | 0.871 / 0.921 / 0.999 |
| 16384 | AoS | 7.470 / 7.577 / 7.697 | 7.400 / 7.573 / 7.688 | 7.382 / 7.539 / 7.693 | 7.265 / 7.385 / 8.089 |
| 16384 | float4 | 6.668 / 6.794 / 7.656 | 6.713 / 6.849 / 7.770 | 7.272 / 7.386 / 8.488 | 6.247 / 6.358 / 8.290 |
| 16384 | SoA | 7.119 / 7.235 / 7.343 | 7.128 / 7.219 / 7.379 | 6.922 / 7.025 / 7.158 | 6.511 / 6.618 / 6.755 |
| 32768 | AoS | 29.325 / 29.654 / 30.020 | 29.338 / 29.573 / 29.994 | 29.329 / 29.562 / 30.230 | 28.240 / 28.600 / 28.912 |
| 32768 | float4 | 25.761 / 26.010 / 26.197 | 25.750 / 26.066 / 26.420 | 25.307 / 25.469 / 26.068 | 24.460 / 24.731 / 25.156 |
| 32768 | SoA | 27.893 / 28.162 / 28.799 | 27.767 / 28.267 / 28.555 | 27.817 / 28.127 / 28.495 | 26.388 / 26.600 / 27.026 |

## Sweep 2 (minimum / median / maximum ms)

| Particles | Kernel | 64 | 128 | 256 | 512 |
|---:|---|---:|---:|---:|---:|
| 1024 | AoS | 0.198 / 0.215 / 0.268 | 0.224 / 0.240 / 0.280 | 0.243 / 0.272 / 0.298 | 0.285 / 0.315 / 0.357 |
| 1024 | float4 | 0.281 / 0.293 / 0.336 | 0.270 / 0.286 / 0.364 | 0.269 / 0.297 / 0.327 | 0.278 / 0.280 / 0.337 |
| 1024 | SoA | 0.163 / 0.178 / 0.229 | 0.188 / 0.188 / 0.244 | 0.185 / 0.202 / 0.266 | 0.238 / 0.258 / 0.311 |
| 4096 | AoS | 0.815 / 0.866 / 0.924 | 0.818 / 0.873 / 0.929 | 0.890 / 0.942 / 1.017 | 1.042 / 1.097 / 1.164 |
| 4096 | float4 | 0.823 / 0.877 / 0.956 | 0.828 / 0.879 / 0.952 | 0.996 / 1.045 / 1.118 | 1.038 / 1.099 / 1.186 |
| 4096 | SoA | 0.659 / 0.706 / 0.770 | 0.658 / 0.707 / 0.750 | 0.699 / 0.764 / 0.843 | 0.876 / 0.926 / 0.985 |
| 16384 | AoS | 7.472 / 7.597 / 8.771 | 7.493 / 7.603 / 7.841 | 7.444 / 7.566 / 9.467 | 7.262 / 7.438 / 7.610 |
| 16384 | float4 | 6.697 / 6.816 / 7.018 | 6.743 / 6.891 / 7.021 | 7.292 / 7.408 / 7.558 | 6.266 / 6.379 / 6.627 |
| 16384 | SoA | 7.182 / 7.275 / 7.474 | 7.172 / 7.247 / 7.473 | 6.996 / 7.078 / 7.173 | 6.554 / 6.655 / 6.792 |
| 32768 | AoS | 29.356 / 29.909 / 30.203 | 29.344 / 29.645 / 29.948 | 29.421 / 29.648 / 29.994 | 28.456 / 28.650 / 28.858 |
| 32768 | float4 | 25.887 / 26.131 / 26.691 | 25.938 / 26.099 / 26.399 | 25.401 / 25.781 / 26.139 | 24.395 / 24.757 / 25.170 |
| 32768 | SoA | 28.064 / 28.283 / 28.713 | 28.054 / 28.254 / 28.665 | 27.725 / 28.373 / 28.651 | 26.402 / 26.595 / 26.958 |

## Conclusions

| Particles | Fastest configuration(s) | Sweep 1 / sweep 2 medians (ms) |
|---:|---|---:|
| 1024 | SoA 64–128 (winner varies) | 0.201 (128) / 0.178 (64) |
| 4096 | SoA 64 (128 nearly tied) | 0.702 / 0.706 |
| 16384 | float4 512 | 6.358 / 6.379 |
| 32768 | float4 512 | 24.731 / 24.757 |

- The 512-thread configuration has the lowest median for all three layouts at 16K and 32K in both sweeps.
- At 16K, float4 with 512 threads is 1.16x faster than its 256-thread baseline in both sweeps. The repeat eliminated the larger float4 timing outliers and its observed range is separated from the 256-thread range.
- At 32K, float4 with 512 threads is 1.03–1.04x faster than its 256-thread baseline. The measured timing ranges do not overlap those of 256 in either sweep.
- At the smaller particle counts, the smaller blocks are generally better for AoS and SoA. The SoA 64/128 ranks are sensitive to measurement variability, especially at 1K.
- The preceding [layout profiles](refined-layout-nsight-compute-2026-12-27.md) identified low achieved occupancy at 16K and a partial wave at 32K. Changes in register distribution, issue scheduling or other factors may contribute to the performance gains. Profile the winning block sizes before attributing the gains to a specific mechanism.

## Reproduce

```powershell
.\build\cmake-release\nbody.exe --tune-blocks 3 24

foreach ($variant in '--validate-rsqrt-refined','--validate-float4-refined','--validate-soa-refined') {
    foreach ($block in 64,128,256,512) {
        .\build\cmake-release\nbody.exe $variant 256 5 $block 0.001
        .\build\cmake-release\nbody.exe $variant 257 2 $block 0.001
        .\build\cmake-release\nbody.exe $variant 16384 1 $block 0.001
        .\build\cmake-release\nbody.exe $variant 32768 1 $block 0.001
    }
}
```
