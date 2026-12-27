#include "nbody/validation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

#include "nbody/cpu_reference.hpp"
#include "nbody/gpu_naive.hpp"
#include "nbody/physics.hpp"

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

}  // namespace

ValidationResult validate_gpu(const std::size_t particle_count, const std::size_t step_count,
                              const unsigned int block_size, const float tolerance,
                              const GpuRunner runner) {
    if (tolerance <= 0.0F || !std::isfinite(tolerance)) {
        throw std::invalid_argument("tolerance must be a finite positive number");
    }

    auto cpu_particles = make_particles(particle_count);
    for (std::size_t step = 0; step < step_count; ++step) {
        advance_cpu(cpu_particles);
    }
    const auto initial_particles = make_particles(particle_count);
    const GpuRunResult gpu_result = runner(initial_particles, step_count, block_size);
    if (gpu_result.particles.size() != particle_count || !has_finite_state(cpu_particles) ||
        !has_finite_state(gpu_result.particles)) {
        const float infinity = std::numeric_limits<float>::infinity();
        return {infinity, infinity, false};
    }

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

ValidationResult validate_naive_gpu(const std::size_t particle_count, const std::size_t step_count,
                                    const unsigned int block_size, const float tolerance) {
    return validate_gpu(particle_count, step_count, block_size, tolerance, run_naive_gpu);
}

ValidationResult validate_tiled_gpu(const std::size_t particle_count, const std::size_t step_count,
                                    const unsigned int block_size, const float tolerance) {
    return validate_gpu(particle_count, step_count, block_size, tolerance, run_tiled_gpu);
}

namespace {

// Independent higher-precision reference for reordered summation experiments.
// Keep the original FP32 reference and its validation criteria unchanged.
struct DoubleParticle {
    double x, y, z;
    double vx, vy, vz;
};

std::vector<DoubleParticle> simulate_double(const std::vector<Particle>& initial, std::size_t steps) {
    std::vector<DoubleParticle> particles;
    particles.reserve(initial.size());
    for (const auto& p : initial) {
        particles.push_back({p.x, p.y, p.z, p.vx, p.vy, p.vz});
    }
    constexpr double dt = physics::kTimeStep;
    constexpr double softening = physics::kSoftening;
    for (std::size_t step = 0; step < steps; ++step) {
        for (std::size_t i = 0; i < particles.size(); ++i) {
            double ax = 0.0, ay = 0.0, az = 0.0;
            for (std::size_t j = 0; j < particles.size(); ++j) {
                if (i == j) {
                    continue;
                }
                const double dx = particles[j].x - particles[i].x;
                const double dy = particles[j].y - particles[i].y;
                const double dz = particles[j].z - particles[i].z;
                const double distance_squared = dx * dx + dy * dy + dz * dz + softening;
                const double inverse = 1.0 / std::sqrt(distance_squared);
                const double inverse_cubed = inverse * inverse * inverse;
                ax += dx * inverse_cubed;
                ay += dy * inverse_cubed;
                az += dz * inverse_cubed;
            }
            particles[i].vx += dt * ax;
            particles[i].vy += dt * ay;
            particles[i].vz += dt * az;
        }
        for (auto& p : particles) {
            p.x += dt * p.vx;
            p.y += dt * p.vy;
            p.z += dt * p.vz;
        }
    }
    return particles;
}

bool report_precision(std::ostream& output, const char* name, const std::vector<DoubleParticle>& reference,
                      const std::vector<Particle>& actual, float tolerance) {
    const double infinity = std::numeric_limits<double>::infinity();
    double position_error = 0.0;
    double velocity_error = 0.0;
    if (actual.size() != reference.size() || !has_finite_state(actual)) {
        position_error = velocity_error = infinity;
    } else {
        for (std::size_t i = 0; i < reference.size(); ++i) {
            const auto& expected = reference[i];
            const auto& p = actual[i];
            if (!std::isfinite(expected.x) || !std::isfinite(expected.y) || !std::isfinite(expected.z) ||
                !std::isfinite(expected.vx) || !std::isfinite(expected.vy) || !std::isfinite(expected.vz)) {
                position_error = velocity_error = infinity;
                break;
            }
            position_error = std::max({position_error, std::fabs(expected.x - p.x),
                                       std::fabs(expected.y - p.y), std::fabs(expected.z - p.z)});
            velocity_error = std::max({velocity_error, std::fabs(expected.vx - p.vx),
                                       std::fabs(expected.vy - p.vy), std::fabs(expected.vz - p.vz)});
        }
    }
    const bool passed = position_error <= tolerance && velocity_error <= tolerance;
    output << name << " | max_position_error=" << position_error
           << " | max_velocity_error=" << velocity_error << " | tolerance=" << tolerance
           << " | result=" << (passed ? "PASS" : "FAIL") << '\n';
    return passed;
}

}  // namespace

bool validate_ilp_precision(std::ostream& output, std::size_t particle_count, std::size_t steps,
                            unsigned int block_size, float tolerance) {
    if (particle_count == 0 || steps == 0 || block_size == 0 ||
        !std::isfinite(tolerance) || tolerance <= 0.0F) {
        throw std::invalid_argument("positive particle count, steps, block size and finite tolerance required");
    }
    const auto initial = make_particles(particle_count);
    const auto reference = simulate_double(initial, steps);
    auto cpu_float = initial;
    for (std::size_t step = 0; step < steps; ++step) {
        advance_cpu(cpu_float);
    }
    output << "FP64 CPU reference | particles=" << particle_count << " | steps=" << steps
           << " | block_size=" << block_size << '\n';
    report_precision(output, "CPU FP32", reference, cpu_float, tolerance);
    report_precision(output, "Refined float4", reference,
                     run_float4_refined_gpu(initial, steps, block_size).particles, tolerance);
    const bool ilp2 = report_precision(output, "float4-ilp2", reference,
                                       run_float4_ilp2_gpu(initial, steps, block_size).particles, tolerance);
    const bool ilp4 = report_precision(output, "float4-ilp4", reference,
                                       run_float4_ilp4_gpu(initial, steps, block_size).particles, tolerance);
    const bool ilp8 = report_precision(output, "float4-ilp8", reference,
                                       run_float4_ilp8_gpu(initial, steps, block_size).particles, tolerance);
    return ilp2 && ilp4 && ilp8;
}

}  // namespace nbody
