# CUDA N-Body Simulator

A learning-focused CUDA project that simulates gravitational interactions between particles. The project will build a CPU reference first, then introduce a GPU kernel and shared-memory tiling while measuring and profiling every change.

## Why this project

An N-body timestep computes the gravitational force on every particle from every other particle. It is a compact, recognisable HPC workload with a clear GPU optimisation path:

1. CPU reference implementation.
2. Naive CUDA kernel: one thread updates one particle.
3. Correctness comparison against the CPU reference.
4. Shared-memory tiled CUDA kernel.
5. Benchmarking and Nsight profiling across particle counts.

## Current status

**Milestone 4 — Benchmark baseline:** complete. The comparison runner measures CPU, naive GPU, and shared-memory tiled GPU medians at 1K, 4K, 16K, and 32K particles. The first recorded local results are in [results/benchmark-2026-12-21.md](results/benchmark-2026-12-21.md).

**Milestone 5 — Nsight Compute profiling:** complete. Full profiles at 16K and 32K show strong cache reuse in the naive kernel and additional instruction overhead in the tiled kernel. See [the profiling comparison](results/nsight-compute-2026-12-25.md) for metrics, commands and the next data-layout experiment.

**Reciprocal-square-root experiment:** implemented and validated with a Newton refinement. The [rsqrt benchmark](results/rsqrt-benchmark-2026-12-25.md) compares original, raw and refined naive and tiled variants. Raw rsqrt fails the default five-step tolerance, while refined rsqrt passes the tested cases.

The [refined-kernel Nsight Compute profiles](results/rsqrt-nsight-compute-2026-12-26.md) show 25–31% lower profiled duration and a more balanced compute/memory workload in the refined naive kernel.

**Refined naive memory-layout experiment:** both float4 and scalar SoA pass CPU-reference validation. The [layout benchmark](results/refined-layout-benchmark-2026-12-26.md) compares all eight GPU variants, with SoA leading at 1K–16K and float4 leading at 32K among validated implementations.

The [layout profiling comparison](results/refined-layout-nsight-compute-2026-12-27.md) documents the reduction in excessive global sectors, changes in instruction counts and occupancy, and the motivation for block-size tuning.

**Block-size tuning:** all three refined naive layouts pass validation at 64, 128, 256 and 512 threads per block. The [block-size benchmark](results/block-size-benchmark-2026-12-27.md) records two 24-sample sweeps. The float4 configuration with 512 threads has the lowest median at both 16K and 32K.

The [block-size profiles](results/block-size-nsight-compute-2026-12-27.md) show higher achieved occupancy and scheduler readiness at 512 threads, with unchanged instruction counts and lower elapsed cycles.

**Loop-unrolling experiment:** explicit float4 factors 2, 4 and 8 pass CPU-reference validation. The [unrolling benchmark](results/unroll-benchmark-2026-12-27.md) compares all eleven kernels and includes embedded disassembly evidence. Automatic unrolling already uses a factor of four, and explicit factor 8 does not establish a meaningful large-count speedup.

The [32K unrolling profiles](results/unroll-nsight-compute-2026-12-27.md) confirm equivalent factor-four code, reduced branch count at factor eight, and unchanged runtime register allocation for those two factors.

**Independent-accumulator ILP experiment:** two, four and eight accumulator variants have been implemented and benchmarked. The [ILP report](results/ilp-benchmark-2026-12-27.md) records the FP32-reference failures, independent FP64-reference diagnostics, and the repeatable 16K ILP8 timing improvement. Strict large-count three-step accuracy remains unresolved for all FP32 variants tested against the FP64 reference.

The [ILP profiles](results/ilp-nsight-compute-2026-12-27.md) show that ILP4 and ILP8 increase register use and reduce theoretical occupancy at 32K with 512 threads per block.

```powershell
.\build\cmake-release\nbody.exe --validate-ilp-precision 32768 1 512 0.001
.\build\cmake-release\nbody.exe --compare-ilp 3 28 512
```

```powershell
.\build\cmake-release\nbody.exe --compare-unroll 3 22 512
```

```powershell
.\build\cmake-release\nbody.exe --tune-blocks 3 24
```

```powershell
.\build\cmake-release\nbody.exe --validate-float4-refined
.\build\cmake-release\nbody.exe --validate-soa-refined
.\build\cmake-release\nbody.exe --compare-layouts 3 21 256
```

```powershell
.\build\cmake-release\nbody.exe --gpu-rsqrt-refined 16384 3 256
.\build\cmake-release\nbody.exe --tiled-rsqrt-refined 16384 3 256
.\build\cmake-release\nbody.exe --validate-rsqrt-refined
.\build\cmake-release\nbody.exe --validate-tiled-rsqrt-refined
.\build\cmake-release\nbody.exe --compare-rsqrt 3 21 256
```

## Prerequisites

- NVIDIA GPU and driver
- CUDA Toolkit 12.x (or a compatible version)
- CMake 3.24+
- A C++17-capable compiler

## Build and run

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
.\build\Release\nbody.exe 1024 10
```

On single-configuration generators, the executable is normally at `build/nbody` instead.

Arguments are the particle count and number of simulation steps. This first version deliberately runs on the CPU; a CUDA implementation will be added only after the reference and its tests are established.

For the CPU scaling baseline, run the project’s target particle counts. One step is the default because CPU all-pairs work grows quadratically; increase it only when the timings are too short to measure reliably.

```powershell
.\build\Release\nbody.exe --benchmark 1 3
ctest --test-dir build -C Release --output-on-failure
```

Each run reports elapsed time, time per step, effective pair-interactions per second, and a checksum. `validation=PASS` means all final positions and velocities are finite; the checksum makes it easy to detect unexpected numerical changes between later GPU validation runs.

## Naive GPU implementation and validation

The naive GPU kernel maps one particle to one CUDA thread. Each thread reads every particle from global memory, calculates its acceleration, and writes the updated particle to a separate device buffer. This is deliberately the baseline CUDA design that the shared-memory-tiled kernel will improve.

```powershell
.\build\Release\nbody.exe --gpu 4096 10 256
.\build\Release\nbody.exe --validate 256 5 256 1e-3
```

GPU timing measures kernels only; it excludes host-device copies. Validation calculates the same number of CPU and GPU steps from identical initial particles and reports the largest component-wise position and velocity errors. A failed validation command exits non-zero.

## Comparison benchmark

Run CPU, naive GPU, and tiled GPU for 1K, 4K, 16K, and 32K particles with identical step counts. Each implementation is warmed once; reported values are medians of the timed repetitions. GPU values use CUDA-event kernel time only, while CPU values time the complete CPU timestep loop.

```powershell
.\build\Release\nbody.exe --compare 1 5 256
```

The output is CSV-shaped so it can be redirected to a dated file under `results/`. Record the GPU model, driver, CUDA version, clocks, and temperature alongside any committed measurement.

For a higher-repetition GPU-only check at 16K and 32K, without rerunning the CPU baseline:

```powershell
.\build\Release\nbody.exe --compare-gpu 3 21 256
```

This output includes minimum, median, and maximum kernel times, so clock or scheduling instability is visible.

## Shared-memory tiled GPU implementation

The tiled kernel cooperatively loads one block of source particles into shared memory, synchronizes the block, and reuses that tile for every thread's force calculation before loading the next tile. It retains the separate input/output buffers used by the naive kernel.

```powershell
.\build\Release\nbody.exe --tiled 4096 10 256
.\build\Release\nbody.exe --validate-tiled 256 5 256 1e-3
```

## Methodology

- Keep a CPU reference for every GPU kernel.
- State numerical tolerances before comparing results.
- Use warm-up runs and median CUDA-event timings for GPU benchmarks.
- Record GPU model, driver, CUDA version, clocks, and temperature with results.
- Pair every performance claim with profiler evidence.

## Simulation images

The `--visualize` command advances the refined naive float4 simulation and exports
768×768 BMP snapshots of the particles projected onto the x-y plane. The first
frame captures the initial state, intermediate frames use the chosen step
interval, and the final frame always captures the requested final step.

![Animated 1024-particle N-body simulation](results/nbody-simulation-60fps.gif)

The animation includes all 1001 frames of the default simulation. Its GIF timing
approximates 60 FPS with a 16.68-second encoded loop. Actual playback timing
depends on the browser.

```powershell
.\build\cmake-release\nbody.exe --visualize 1024 4000 4 512 results/generated/nbody-animation 2 0.0001
```

Arguments are particle count, timestep count, frame interval, block size,
output directory, view half-extent and timestep (default `0.0001`). The default
run uses 1024 particles, 4000 steps, and a frame every 4 steps, covering a
physical duration of 0.4 across 1001 frames. The projection has fixed bounds of
`[-half_extent, +half_extent]` along both axes. Increasing the extent captures
particles that move further from the origin. Each output line reports the number
of particles inside the viewport. Use an empty output directory for each run.

Open `animation.html` in the output directory to play the simulation on a loop,
pause, seek through frames, restart, or adjust playback speed. The player defaults
to 60 FPS, so the default animation lasts approximately 16.7 seconds per loop.

```powershell
Start-Process results/generated/nbody-animation/animation.html
```

Keep the player and its BMP files together. A default run generates about 1.65
GiB of uncompressed BMP frames. Increase the frame interval to reduce the output
size and the number of energy samples.

Each run writes `energy.csv` with physical time, total kinetic and softened
gravitational potential energy, their sum, and the signed relative change in
total energy from the initial state. Energy is calculated in double precision
at each saved frame, with each particle pair counted once. Relative drift is
left blank if initial total energy is zero. To compare with the benchmark
timestep of `0.01` over the same physical duration, run:

```powershell
.\build\cmake-release\nbody.exe --visualize 1024 40 5 512 results/generated/nbody-dt-0p01 2 0.01
```

Frames use the same refined force law and integration scheme as the benchmark
kernels, which retain their `0.01` timestep. The renderer transfers the particle
state between intervals and writes the images on the CPU. The sequence is
intended for visualization.

The [timestep experiment](results/visualization-energy-2026-12-27.md) compares
energy drift and particle dispersion at `0.01`, `0.001` and `0.0001`, and explains
the choice of visualization default.
The earlier [FP64 diagnostic](results/ilp-benchmark-2026-12-27.md) documents
limitations of strict long-trajectory numerical agreement.

## Planned layout

```text
src/       CLI, CPU reference, benchmarks, and future CUDA kernels
include/   shared particle and simulation interfaces
tests/     correctness tests
results/   versioned benchmark summaries (not profiler captures)
docs/      optimisation notes and figures
```

## Licence

MIT
