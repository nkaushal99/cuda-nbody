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

}  // namespace nbody
