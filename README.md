# CUDA N-Body Simulator

A CUDA C++ implementation of an all-pairs gravitational N-body simulation,
developed through CPU and GPU baselines, numerical validation, benchmarking,
and iterative optimisation with NVIDIA Nsight Compute.

The project explores how arithmetic instructions, memory layout, launch
configuration, loop unrolling, and instruction-level parallelism affect GPU
performance on an NVIDIA GeForce RTX 3050 Laptop GPU.

![Animated 1024-particle N-body simulation](results/nbody-simulation-60fps.gif)

*1,024 particles, 4,000 simulation steps, and 1,001 frames. The GIF approximates
60 FPS with a 16.68-second encoded loop. Browser playback speed may vary.*

## Results at a glance

- **1.74× GPU speedup** for refined float4 versus the original naive kernel at
  32,768 particles, across two matched benchmark sweeps.
- **9.00 ms** profiled duration for one refined float4 timestep at 32,768
  particles and 512 threads per block.
- **0.44% maximum absolute energy drift across nine sampled snapshots** at a
  visualization timestep of 0.0001 over a physical duration of 0.4.

### GPU benchmark

Recorded on the RTX 3050 Laptop GPU using CUDA 13.5.37, driver 621.47,
and a Release build. Both sweeps measured 28 samples per variant after warm-up,
with three simulation steps and 512 threads per block. The values are CUDA-event
kernel medians in milliseconds and exclude allocation and host-device transfers.

| Kernel | 16K (sweep 1 / 2) | 32K (sweep 1 / 2) |
|---|---:|---:|
| Original naive | 9.810 / 9.869 | 45.420 / 45.698 |
| Original tiled | 10.668 / 10.657 | 42.607 / 42.672 |
| Refined naive AoS | 7.309 / 7.744 | 29.850 / 29.771 |
| Refined float4 | 6.272 / 6.278 | **26.023 / 26.266** |
| Refined SoA | 6.560 / 6.567 | 28.235 / 28.124 |
| Float4 unroll 8 | 6.253 / 6.234 | 26.139 / 26.088 |
| Float4 ILP8 | **5.691 / 5.715** | 26.539 / 26.469 |

The refined float4 kernel with 512 threads per block is the preferred 32K
configuration. ILP8 achieved approximately 1.10× speedup at 16K, but its
longer-trajectory numerical accuracy remains unresolved. See the
[full benchmark and precision diagnostics](results/ilp-benchmark-2026-12-27.md).

## Implementation and experiments

Each timestep evaluates softened Newtonian gravitational acceleration from all
other particles, with unit masses and gravitational constant G = 1. The
all-pairs algorithm has O(N²) work per step. The simulator uses semi-implicit
Euler integration and separate current/next device buffers so every GPU thread
reads positions from the same simulation state.

| Experiment | Outcome | Evidence |
|---|---|---|
| CPU reference and naive CUDA | Implemented and validated one thread per target particle | [Baseline](results/benchmark-2026-12-21.md) |
| Shared-memory tiling | Modest 1.05–1.08× speedup in the repeated original-kernel large-count benchmarks. Cache reuse and tile-management overhead limited the gain | [Benchmark](results/benchmark-2026-12-21.md), [profile](results/nsight-compute-2026-12-25.md) |
| Refined reciprocal square root | Newton refinement retained the tested numerical tolerance. Profiled naive duration fell by 28–31% | [Benchmark](results/rsqrt-benchmark-2026-12-25.md), [profile](results/rsqrt-nsight-compute-2026-12-26.md) |
| AoS, float4, scalar SoA | At 32K, float4 reduced excessive theoretical global sectors from 44% to approximately 0% and reduced instruction count | [Benchmark](results/refined-layout-benchmark-2026-12-26.md), [profile](results/refined-layout-nsight-compute-2026-12-27.md) |
| Block-size tuning | Tested 64, 128, 256 and 512 threads. Float4 with 512 threads led at 16K and 32K | [Benchmark](results/block-size-benchmark-2026-12-27.md), [profile](results/block-size-nsight-compute-2026-12-27.md) |
| Explicit loop unrolling | Factors 2, 4 and 8 evaluated. The compiler already unrolled the baseline by four. Factor 8 halved branch instructions with no meaningful repeated 32K timing gain | [Benchmark](results/unroll-benchmark-2026-12-27.md), [profile](results/unroll-nsight-compute-2026-12-27.md) |
| Independent accumulators (ILP) | Factors 2, 4 and 8 evaluated. ILP4 and ILP8 used 48 and 56 registers per thread and reduced theoretical occupancy to 66.67% at 32K | [Benchmark](results/ilp-benchmark-2026-12-27.md), [profile](results/ilp-nsight-compute-2026-12-27.md) |
| Energy tracking and visualization | Reduced numerical energy drift through timestep refinement and generated continuous playback | [Energy study](results/visualization-energy-2026-12-27.md) |

The measurements demonstrate the trade-offs between instruction count, register
pressure, occupancy, scheduler readiness and cache traffic. The refined
float4 kernel's 32K profile shows 82.75% SM throughput and 0.13% DRAM
throughput, indicating that on-chip execution is the major performance concern
for the tested workload.

## Build and run

Prerequisites are an NVIDIA GPU and compatible driver, CUDA Toolkit, CMake
3.24 or newer, and a C++17-capable compiler. NVIDIA Nsight Compute is required
for the profiling commands.

From a Visual Studio Developer PowerShell on Windows, run:

```powershell
cmake -S . -B build/cmake-release -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake-release
ctest --test-dir build/cmake-release --output-on-failure

.\build\cmake-release\nbody.exe 1024 10
.\build\cmake-release\nbody.exe --gpu 4096 10 256
.\build\cmake-release\nbody.exe --tiled 4096 10 256
.\build\cmake-release\nbody.exe --float4-refined 32768 3 512
```

The GPU commands take particle count, step count and threads per block. GPU
validation compares component-wise position and velocity errors against a CPU
reference from identical initial conditions and returns a nonzero exit code
when the tolerance is exceeded.

```powershell
.\build\cmake-release\nbody.exe --validate 256 5 256 0.001
.\build\cmake-release\nbody.exe --validate-tiled 256 5 256 0.001
.\build\cmake-release\nbody.exe --validate-float4-refined 256 5 512 0.001
.\build\cmake-release\nbody.exe --validate-ilp-precision 32768 1 512 0.001
```

The independent FP64 diagnostic exposes strict large-count absolute-error
failures across FP32 variants, particularly over multiple steps. These
limitations and the changed floating-point summation order of the ILP kernels
are documented in the benchmark report.

### Reproduce benchmarks and profiling

```powershell
.\build\cmake-release\nbody.exe --benchmark 1 3
.\build\cmake-release\nbody.exe --compare 1 5 256
.\build\cmake-release\nbody.exe --compare-gpu 3 21 256
.\build\cmake-release\nbody.exe --compare-rsqrt 3 21 256
.\build\cmake-release\nbody.exe --compare-layouts 3 21 256
.\build\cmake-release\nbody.exe --tune-blocks 3 24
.\build\cmake-release\nbody.exe --compare-unroll 3 22 512
.\build\cmake-release\nbody.exe --compare-ilp 3 28 512
```

Profile the preferred 32K configuration with NVIDIA Nsight Compute:

```powershell
ncu --set full --launch-count 1 --export build/float4-32k-512 .\build\cmake-release\nbody.exe --float4-refined 32768 3 512
```

The results reports record the measurement conditions, profiler metrics and
experiment-specific reproduction commands.

## Simulation images

Generate the default animation with an empty output directory:

```powershell
.\build\cmake-release\nbody.exe --visualize 1024 4000 4 512 results/generated/nbody-animation 2 0.0001
Start-Process results/generated/nbody-animation/animation.html
```

The arguments following `--visualize` are particle count, step count, frame
interval, block size, output directory, view half-extent and timestep. The
default run saves one frame every four simulation steps, including the initial
and final states.

The HTML player supports looping, pause, restart, timeline scrubbing and
adjustable playback speed. Its default is 60 FPS. Keep the player and its BMP
files together. A default run produces about 1.65 GiB of uncompressed
768 × 768 BMP frames, projected onto the x-y plane within fixed bounds of
−2 to +2 by default.

### Numerical stability

The original visualization dispersed rapidly after gravitational collapse.
The energy study used the same initial particles and physical duration of
0.4 for all three timesteps.

| Timestep | Total energy drift at time 0.10 | Final drift at time 0.40 |
|---:|---:|---:|
| 0.01 | +102.32% | +95.99% |
| 0.001 | +22.87% | +57.33% |
| 0.0001 | +0.44% | −0.000395% |

The smaller timestep substantially reduced energy error and preserved a dense
gravitational core. The visualization defaults to 0.0001, while the established
performance benchmarks use 0.01 for reproducibility.

Each run writes `energy.csv` containing physical time, total kinetic energy,
softened gravitational potential energy, total energy, signed energy change
and visible particle count. Energy is evaluated in double precision with each
particle pair counted once. See the [energy conservation study](results/visualization-energy-2026-12-27.md)
and [matched-time visual comparison](results/visualization-timestep-comparison.png).

## Repository structure

```text
include/nbody/    Public interfaces, particle types and physics constants
src/              CPU reference, CUDA kernels, benchmarks, validation and renderer
results/          Recorded benchmark and profiling reports, figures and animation
CMakeLists.txt    Build configuration and CTest smoke tests
```

Generated simulation data and raw profiler reports are ignored by Git.

## Licence

[MIT](LICENSE)
