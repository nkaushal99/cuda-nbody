# Reciprocal-square-root experiment

## Configuration

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, driver 621.47, CUDA 13.5.37.
- CMake Release build, 256 threads per block.
- All-pairs force expression, AoS storage and integration order are retained. The only kernel change is the inverse-distance calculation.
- No global fast-math flag was introduced.
- Benchmark: three timesteps, one warm-up per variant and particle count, 21 measured samples with rotating variant order. CUDA-event times exclude allocation and copies.
- GPU state before the final run: 51.59 C, 15.47 W, 1695 MHz. Immediately after: 59.69 C, 79.04 W, 1957 MHz.

The original calculation uses `1.0F / sqrtf(distance_squared)`. The raw variant uses `rsqrtf(distance_squared)`. The refined variant uses a Newton correction with fused operations:

```cpp
const float inverse = rsqrtf(distance_squared);
const float residual = fmaf(-distance_squared, inverse * inverse, 1.0F);
return fmaf(0.5F * inverse, residual, inverse);
```

## Numerical validation

All values are maximum absolute component errors against the CPU reference. The threshold remains 0.001 for both position and velocity. Naive and tiled versions of each method returned the same errors at the displayed precision.

| Particles | Steps | Block | Raw position error | Raw velocity error | Raw result | Refined position error | Refined velocity error | Refined result |
|---:|---:|---:|---:|---:|---|---:|---:|---|
| 1 | 5 | 256 | 0 | 0 | PASS | 0 | 0 | PASS |
| 100 | 1 | 64 | 5.96046e-08 | 4.76837e-07 | PASS | 5.96046e-08 | 3.57628e-07 | PASS |
| 256 | 1 | 256 | 5.96046e-08 | 9.53674e-07 | PASS | 5.96046e-08 | 9.53674e-07 | PASS |
| 256 | 3 | 256 | 3.69549e-06 | 0.000370026 | PASS | 3.69549e-06 | 0.000370026 | PASS |
| 256 | 5 | 256 | 1.99676e-05 | 0.00199509 | FAIL | 1.10865e-05 | 0.000513077 | PASS |
| 257 | 2 | 128 | 5.96046e-08 | 1.90735e-06 | PASS | 5.96046e-08 | 7.62939e-06 | PASS |
| 1024 | 1 | 256 | 5.96046e-08 | 4.76837e-06 | PASS | 5.96046e-08 | 4.76837e-06 | PASS |

The original naive and tiled kernels both pass the five-step validation with maximum position error 1.0848e-05 and velocity error 0.000513077. The raw variants fail the same test and remain experimental. The refined variants pass all listed tests, including partial blocks and a single particle.

## Median kernel time (ms for three timesteps)

| Particles | Naive | Tiled | Naive raw | Tiled raw | Naive refined | Tiled refined |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.603 | 0.446 | 0.272 | 0.271 | 0.245 | 0.278 |
| 4096 | 2.464 | 1.807 | 1.012 | 1.115 | 1.037 | 1.125 |
| 16384 | 10.080 | 11.115 | 6.752 | 7.188 | 7.352 | 8.348 |
| 32768 | 45.422 | 41.586 | 26.652 | 26.683 | 28.502 | 31.798 |

## Measured ranges (min–max ms)

| Particles | Naive | Tiled | Naive raw | Tiled raw | Naive refined | Tiled refined |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.567–0.624 | 0.445–0.495 | 0.227–0.559 | 0.269–0.320 | 0.243–0.294 | 0.275–0.325 |
| 4096 | 2.118–2.519 | 1.562–1.845 | 0.858–1.058 | 0.954–1.198 | 0.900–1.132 | 0.969–1.213 |
| 16384 | 9.976–10.399 | 10.958–12.045 | 6.669–6.928 | 7.078–7.310 | 7.268–7.464 | 8.257–8.484 |
| 32768 | 45.215–46.527 | 41.142–42.550 | 26.443–26.857 | 26.369–27.118 | 28.117–28.851 | 30.649–32.387 |

## Conclusion

The refined naive kernel is the fastest variant that passed every validation case. At 16K it is 1.37x faster than the original naive kernel and 1.51x faster than the original tiled kernel. At 32K it is 1.59x faster than the original naive and 1.46x faster than the original tiled kernel. The refined tiled variant also improves its matching baseline at all four sizes.

The earlier [Nsight Compute analysis](nsight-compute-2026-12-25.md) motivated targeting compute efficiency. These benchmarks support that choice. Profiling the refined kernel is needed to establish its current bottleneck and verify changes in instructions and compute utilization.

## Reproduce

```powershell
.\build\cmake-release\nbody.exe --validate-rsqrt
.\build\cmake-release\nbody.exe --validate-tiled-rsqrt
.\build\cmake-release\nbody.exe --validate-rsqrt-refined
.\build\cmake-release\nbody.exe --validate-tiled-rsqrt-refined
.\build\cmake-release\nbody.exe --compare-rsqrt 3 21 256
```

The first two commands are expected to return a non-zero exit code for the default five-step validation. The refined variants are the validated candidates.
