#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr float kTimeStep = 0.01F;
constexpr float kSoftening = 1.0e-4F;

struct Particle {
    float x;
    float y;
    float z;
    float vx;
    float vy;
    float vz;
};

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

std::size_t parse_positive_size(const char* argument, const char* label) {
    try {
        const auto parsed = std::stoull(argument);
        if (parsed == 0) {
            throw std::invalid_argument("zero");
        }
        return static_cast<std::size_t>(parsed);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(label) + " must be a positive integer");
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const std::size_t particle_count = argc > 1 ? parse_positive_size(argv[1], "particle count") : 1024;
        const std::size_t step_count = argc > 2 ? parse_positive_size(argv[2], "step count") : 10;

        auto particles = make_particles(particle_count);
        for (std::size_t step = 0; step < step_count; ++step) {
            advance_cpu(particles);
        }

        const Particle& first = particles.front();
        std::cout << std::fixed << std::setprecision(6)
                  << "Completed " << step_count << " CPU step(s) for " << particle_count << " particles.\n"
                  << "First particle position: (" << first.x << ", " << first.y << ", " << first.z << ")\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\nUsage: nbody [particle_count] [step_count]\n";
        return EXIT_FAILURE;
    }
}
