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

**Milestone 1 — CPU reference:** in progress. The starter program initialises a deterministic particle system and advances it with a simple CPU all-pairs force calculation.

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

## Methodology

- Keep a CPU reference for every GPU kernel.
- State numerical tolerances before comparing results.
- Use warm-up runs and median CUDA-event timings for GPU benchmarks.
- Record GPU model, driver, CUDA version, clocks, and temperature with results.
- Pair every performance claim with profiler evidence.

## Planned layout

```text
src/       simulation and CUDA kernels
include/   shared data structures
tests/     correctness tests
results/   versioned benchmark summaries (not profiler captures)
docs/      optimisation notes and figures
```

## Licence

MIT
