#pragma once

#include <vector>

#include "nbody/particle.hpp"

namespace nbody {

struct GpuRunResult {
    std::vector<Particle> particles;
    float kernel_milliseconds;
};

GpuRunResult run_naive_gpu(const std::vector<Particle>& initial_particles, std::size_t step_count,
                           unsigned int block_size);
GpuRunResult run_tiled_gpu(const std::vector<Particle>& initial_particles, std::size_t step_count,
                           unsigned int block_size);
GpuRunResult run_naive_rsqrt_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                unsigned int block_size);
GpuRunResult run_tiled_rsqrt_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                unsigned int block_size);
GpuRunResult run_naive_refined_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                  unsigned int block_size);
GpuRunResult run_tiled_refined_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                  unsigned int block_size);
GpuRunResult run_float4_refined_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                   unsigned int block_size);
GpuRunResult run_float4_refined_gpu_with_timestep(const std::vector<Particle>& initial_particles,
                                                 std::size_t steps, unsigned int block_size, float timestep);
GpuRunResult run_soa_refined_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                unsigned int block_size);
GpuRunResult run_float4_unroll2_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                   unsigned int block_size);
GpuRunResult run_float4_unroll4_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                   unsigned int block_size);
GpuRunResult run_float4_unroll8_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                   unsigned int block_size);
GpuRunResult run_float4_ilp2_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                unsigned int block_size);
GpuRunResult run_float4_ilp4_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                unsigned int block_size);
GpuRunResult run_float4_ilp8_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                unsigned int block_size);
using GpuRunner = GpuRunResult (*)(const std::vector<Particle>&, std::size_t, unsigned int);

}  // namespace nbody
