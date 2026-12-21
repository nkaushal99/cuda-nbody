#include "nbody/validation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "nbody/cpu_reference.hpp"
#include "nbody/gpu_naive.hpp"

namespace nbody {
namespace {

float particle_position_error(const Particle& expected, const Particle& actual) {
    return std::max({std::fabs(expected.x - actual.x), std::fabs(expected.y - actual.y),
                     std::fabs(expected.z - actual.z)});
}

float particle_velocity_error(const Particle& expected, const Particle& actual) {
    return std::max({std::fabs(expected.vx - actual.vx), std::fabs(expected.vy - actual.vy),
                     std::fabs(expected.vz - actual.vz)});
}

ValidationResult validate_gpu(const std::size_t particle_count, const std::size_t step_count,
                              const unsigned int block_size, const float tolerance,
                              const bool use_tiled_kernel) {
    if (tolerance <= 0.0F || !std::isfinite(tolerance)) {
        throw std::invalid_argument("tolerance must be a finite positive number");
    }

    auto cpu_particles = make_particles(particle_count);
    for (std::size_t step = 0; step < step_count; ++step) {
        advance_cpu(cpu_particles);
    }
    const auto initial_particles = make_particles(particle_count);
    const GpuRunResult gpu_result = use_tiled_kernel
                                        ? run_tiled_gpu(initial_particles, step_count, block_size)
                                        : run_naive_gpu(initial_particles, step_count, block_size);

    float max_position_error = 0.0F;
    float max_velocity_error = 0.0F;
    for (std::size_t index = 0; index < particle_count; ++index) {
        max_position_error = std::max(max_position_error,
                                      particle_position_error(cpu_particles[index], gpu_result.particles[index]));
        max_velocity_error = std::max(max_velocity_error,
                                      particle_velocity_error(cpu_particles[index], gpu_result.particles[index]));
    }

    return ValidationResult{max_position_error, max_velocity_error,
                            max_position_error <= tolerance && max_velocity_error <= tolerance};
}

}  // namespace

ValidationResult validate_naive_gpu(const std::size_t particle_count, const std::size_t step_count,
                                    const unsigned int block_size, const float tolerance) {
    return validate_gpu(particle_count, step_count, block_size, tolerance, false);
}

ValidationResult validate_tiled_gpu(const std::size_t particle_count, const std::size_t step_count,
                                    const unsigned int block_size, const float tolerance) {
    return validate_gpu(particle_count, step_count, block_size, tolerance, true);
}

}  // namespace nbody
