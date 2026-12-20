#include "nbody/cpu_reference.hpp"

#include <cmath>

namespace nbody {
namespace {

constexpr float kTimeStep = 0.01F;
constexpr float kSoftening = 1.0e-4F;

}  // namespace

std::vector<Particle> make_particles(const std::size_t count) {
    std::vector<Particle> particles(count);
    for (std::size_t index = 0; index < count; ++index) {
        const float value = static_cast<float>(index);
        particles[index] = Particle{
            std::sin(value * 0.13F), std::cos(value * 0.17F),
            std::sin(value * 0.19F), 0.0F, 0.0F, 0.0F};
    }
    return particles;
}

void advance_cpu(std::vector<Particle>& particles) {
    for (std::size_t i = 0; i < particles.size(); ++i) {
        float ax = 0.0F;
        float ay = 0.0F;
        float az = 0.0F;

        for (std::size_t j = 0; j < particles.size(); ++j) {
            if (i == j) {
                continue;
            }

            const float dx = particles[j].x - particles[i].x;
            const float dy = particles[j].y - particles[i].y;
            const float dz = particles[j].z - particles[i].z;
            const float distance_squared = dx * dx + dy * dy + dz * dz + kSoftening;
            const float inverse_distance = 1.0F / std::sqrt(distance_squared);
            const float inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance;

            ax += dx * inverse_distance_cubed;
            ay += dy * inverse_distance_cubed;
            az += dz * inverse_distance_cubed;
        }

        particles[i].vx += kTimeStep * ax;
        particles[i].vy += kTimeStep * ay;
        particles[i].vz += kTimeStep * az;
    }

    for (Particle& particle : particles) {
        particle.x += kTimeStep * particle.vx;
        particle.y += kTimeStep * particle.vy;
        particle.z += kTimeStep * particle.vz;
    }
}

bool has_finite_state(const std::vector<Particle>& particles) {
    for (const Particle& particle : particles) {
        if (!std::isfinite(particle.x) || !std::isfinite(particle.y) || !std::isfinite(particle.z) ||
            !std::isfinite(particle.vx) || !std::isfinite(particle.vy) || !std::isfinite(particle.vz)) {
            return false;
        }
    }
    return true;
}

double state_checksum(const std::vector<Particle>& particles) {
    double checksum = 0.0;
    for (const Particle& particle : particles) {
        checksum += static_cast<double>(particle.x) + static_cast<double>(particle.y) +
                    static_cast<double>(particle.z) + static_cast<double>(particle.vx) +
                    static_cast<double>(particle.vy) + static_cast<double>(particle.vz);
    }
    return checksum;
}

}  // namespace nbody
