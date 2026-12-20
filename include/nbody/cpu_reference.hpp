#pragma once

#include <cstddef>
#include <vector>
#include "nbody/particle.hpp"

namespace nbody {

std::vector<Particle> make_particles(std::size_t count);
void advance_cpu(std::vector<Particle>& particles);
bool has_finite_state(const std::vector<Particle>& particles);
double state_checksum(const std::vector<Particle>& particles);

}  // namespace nbody
