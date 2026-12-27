#pragma once

#include <cstddef>
#include <filesystem>
#include <iosfwd>

namespace nbody {

void render_simulation(std::ostream& output, std::size_t particle_count,
                       std::size_t step_count, std::size_t frame_interval,
                       unsigned int block_size, const std::filesystem::path& directory,
                       float half_extent, float timestep);

}  // namespace nbody
