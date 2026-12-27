# Independent-accumulator ILP experiment

## Implementation and measurement

- GPU: RTX 3050 Laptop, driver 621.47, CUDA 13.5.37, CMake Release, architecture 75 with PTX for runtime compilation.
- Each thread has 2, 4 or 8 independent acceleration vectors, each accumulating every corresponding Nth source interaction. A pairwise reduction joins the vectors before integration. The refined reciprocal square root, float4 layout and input/output buffering are retained.
- The main interaction loop is explicitly unrolled to match the accumulator count. The final implementation separates groups before and after the target particle's group, preserving the self-interaction skip while avoiding a per-interaction branch in full groups. The tail handles arbitrary particle counts.
- The initial version with an individual self check in each lane was slower. At 32K its medians were 37.576, 37.314 and 37.216 ms for factors 2, 4 and 8, respectively, versus 25.853 ms for automatic float4. Embedded disassembly showed a branch per lane plus the loop branch. The revised loop has one backward branch per group with 2, 4 or 8 reciprocal-square-root instructions. Embedded SM 7.5 register counts are 41, 55 and 64 respectively, without local allocations. Actual SM 8.6 resource use requires profiling.
- Final benchmarks use three timesteps, 512 threads per block, one warm-up and 28 timed samples per variant (two complete rotations through all 14 variants), repeated in two sweeps. CPU references are used for accuracy checks. CUDA-event timings exclude allocations and transfers.
- Sweep 1 GPU state before/after: 55.38/68.34 C, 5.20/74.96 W, 210/1935 MHz graphics, 405/6001 MHz memory.
- Sweep 2 GPU state before/after: 58.03/71.31 C, 5.13/79.79 W, 210/1845 MHz graphics, 405/6001 MHz memory.

## Existing FP32-reference validation

The established absolute component tolerance of 0.001 remains unchanged. Results below show max position and velocity errors for the revised kernels. Sixteen of 21 tests passed, with failures marked in the table.

| Particles/steps/block | ILP2 position / velocity | ILP4 position / velocity | ILP8 position / velocity |
|---|---:|---:|---:|
| 1/5/64 | 0 / 0 | 0 / 0 | 0 / 0 |
| 7/3/64 | 5.96e-08 / 2.03e-07 | 5.96e-08 / 2.38e-07 | 5.96e-08 / 1.86e-07 |
| 256/5/512 | 1.12e-05 / **0.00108528 (FAIL)** | 1.11e-05 / 0.000593185 | 1.08e-05 / 0.000959396 |
| 257/2/128 | 1.19e-07 / 5.72e-06 | 1.19e-07 / 7.63e-06 | 1.19e-07 / 5.72e-06 |
| 1024/1/256 | 1.79e-07 / 1.53e-05 | 1.79e-07 / 1.53e-05 | 1.79e-07 / 1.72e-05 |
| 16384/1/512 | 1.14e-05 / **0.00114441 (FAIL)** | 8.52e-06 / 0.000854492 | 8.82e-06 / 0.000885010 |
| 32768/1/512 | 2.79e-05 / **0.00279236 (FAIL)** | 2.50e-05 / **0.00250244 (FAIL)** | 2.35e-05 / **0.00234985 (FAIL)** |

The change in accumulation order means agreement with the original FP32 sequential sum is no longer sufficient to assess accuracy. The following independent diagnostic retains the same tolerance and inputs but uses double-precision CPU state and arithmetic.

## FP64 CPU-reference validation

The FP64 integrator performs the same softened all-pairs force and timestep updates starting from the same FP32 initial particle data. It retains full double precision throughout all timesteps. Max absolute velocity component errors are shown below (all position errors are also checked). Bold entries exceed the existing 0.001 tolerance.

| Particles / steps | CPU FP32 | Refined float4 | ILP2 | ILP4 | ILP8 |
|---|---:|---:|---:|---:|---:|
| 256 / 5 | 0.000811479 | 0.000497860 | 0.000373779 | 0.000956577 | **0.00145058** |
| 257 / 2 | 7.74805e-05 | 7.17585e-05 | 7.17585e-05 | 6.98512e-05 | 7.17585e-05 |
| 1024 / 1 | 1.51615e-05 | 1.36717e-05 | 8.93551e-06 | 1.02897e-05 | 1.15106e-05 |
| 16384 / 1 | 0.000830041 | 0.000825803 | 0.000465777 | 0.000307823 | 0.000264347 |
| 32768 / 1 | **0.00238414** | **0.00238414** | **0.00134744** | 0.000551711 | 0.000429476 |
| 16384 / 3 | **0.711147** | **0.658958** | **0.607442** | **0.225998** | **0.211435** |
| 32768 / 3 | **0.843128** | **0.856898** | **0.569130** | **0.600470** | **0.411237** |

At 32768 positions error (one step): CPU FP32 and refined float4 2.37924e-05, ILP2 1.34584e-05, ILP4 5.53074e-06 and ILP8 4.27090e-06. The independent reference shows that ILP4 and ILP8 improve one-step accuracy at 32K even when their disagreement with the sequential FP32 reference is outside the tolerance.

At 16384/32768 over three steps, every FP32 implementation in this accuracy comparison exceeds the strict tolerance in both position and velocity. Maximum position errors range from 0.00206735–0.00750827 at 16K and 0.00411186–0.00858833 at 32K. This is a simulation accuracy limitation of the tested FP32 trajectory and timestep. A revised accuracy contract or integrator would require a separate experiment. The performance results are therefore measured comparisons with known accuracy limitations, rather than evidence of a fully validated large-count three-step simulation.

ILP4 passes all five small/multistep and large/one-step FP64 cases. ILP2 and ILP8 each fail one of those five cases. All three fail both large/three-step cases.

## Kernel medians (ms, sweep 1 / sweep 2)

| Kernel | 1K | 4K | 16K | 32K |
|---|---:|---:|---:|---:|
| Original naive | 0.555 / 0.594 | 2.176 / 2.194 | 9.810 / 9.869 | 45.420 / 45.698 |
| Original tiled | 0.497 / 0.499 | 1.739 / 1.767 | 10.668 / 10.657 | 42.607 / 42.672 |
| Naive raw rsqrt | 0.239 / 0.239 | 0.899 / 0.904 | 6.443 / 6.445 | 26.940 / 27.049 |
| Tiled raw rsqrt | 0.308 / 0.308 | 1.100 / 1.106 | 6.777 / 6.811 | 27.712 / 27.900 |
| Refined naive AoS | 0.287 / 0.287 | 1.080 / 1.101 | 7.309 / 7.744 | 29.850 / 29.771 |
| Refined tiled AoS | 0.326 / 0.367 | 1.150 / 1.168 | 7.771 / 7.745 | 32.428 / 32.643 |
| Refined float4 | 0.279 / 0.280 | 1.066 / 1.102 | 6.272 / 6.278 | 26.023 / 26.266 |
| Refined SoA | 0.258 / 0.258 | 0.902 / 0.929 | 6.560 / 6.567 | 28.235 / 28.124 |
| Float4 unroll 2 | 0.317 / 0.317 | 1.308 / 1.310 | 6.535 / 6.544 | 29.752 / 30.484 |
| Float4 unroll 4 | 0.279 / 0.280 | 1.086 / 1.091 | 6.318 / 6.319 | 26.374 / 26.371 |
| Float4 unroll 8 | 0.255 / 0.255 | 0.998 / 1.013 | 6.253 / 6.234 | 26.139 / 26.088 |
| Float4 ILP2 | 0.289 / 0.289 | 1.188 / 1.193 | 6.155 / 6.110 | 28.228 / 28.564 |
| Float4 ILP4 | 0.279 / 0.280 | 1.072 / 1.092 | 6.277 / 6.289 | 27.541 / 27.989 |
| Float4 ILP8 | 0.273 / 0.308 | 1.087 / 1.108 | 5.691 / 5.715 | 26.539 / 26.469 |

## ILP timing ranges (min–max ms, sweep 1 / sweep 2)

| Particles | Automatic float4 | ILP2 | ILP4 | ILP8 |
|---:|---:|---:|---:|---:|
| 1024 | 0.249–0.332 / 0.279–0.341 | 0.258–0.342 / 0.288–0.341 | 0.249–0.341 / 0.278–0.338 | 0.244–0.325 / 0.272–0.327 |
| 4096 | 1.057–1.118 / 1.057–1.260 | 1.154–2.880 / 1.153–2.401 | 1.052–1.900 / 1.054–2.546 | 1.071–2.338 / 1.072–2.446 |
| 16384 | 6.160–8.297 / 6.213–8.218 | 5.999–8.746 / 5.990–8.614 | 6.085–8.478 / 6.104–8.362 | 5.546–8.139 / 5.578–8.189 |
| 32768 | 24.175–29.279 / 24.294–27.398 | 25.536–29.772 / 25.919–29.494 | 25.237–29.052 / 25.457–29.344 | 24.133–28.695 / 24.561–29.722 |

## Conclusions

- The branch-split implementation is substantially faster than the initial ILP prototype.
- At 16K, ILP8 gives approximately 1.10x speedup versus the refined automatic float4 baseline in both sweeps (1.102x and 1.098x). ILP4 has essentially the same runtime as the baseline.
- At 32K, the automatic float4 and single-accumulator unroll-8 versions remain marginally faster than ILP8. The ranges overlap. ILP4 and ILP2 regress at this count.
- The FP64 comparison demonstrates improved large-count one-step accuracy for ILP4 and ILP8, but the existing strict absolute tolerance is not universally satisfied. The 16K ILP8 performance improvement is experimental until the numerical criteria for longer trajectories are resolved.
- The subsequent [runtime profiles](ilp-nsight-compute-2026-12-27.md) identify register-limited occupancy for ILP4 and ILP8 at 32K with 512 threads per block.

## Reproduce

```powershell
foreach ($factor in 2,4,8) {
    .\build\cmake-release\nbody.exe "--validate-float4-ilp$factor" 256 5 512 0.001
    .\build\cmake-release\nbody.exe "--validate-float4-ilp$factor" 32768 1 512 0.001
}
.\build\cmake-release\nbody.exe --validate-ilp-precision 32768 1 512 0.001
.\build\cmake-release\nbody.exe --compare-ilp 3 28 512
```

Some validation commands intentionally return nonzero for the failures described above.
