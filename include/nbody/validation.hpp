#pragma once

#include <cstddef>
#include <iosfwd>
#include "nbody/gpu_naive.hpp"

namespace nbody {

struct ValidationResult {
    float max_position_error;
    float max_velocity_error;
    bool passed;
};
ValidationResult validate_gpu(std::size_t particle_count, std::size_t step_count,
                              unsigned int block_size, float tolerance, GpuRunner runner);

ValidationResult validate_naive_gpu(std::size_t particle_count, std::size_t step_count,
                                    unsigned int block_size, float tolerance);
ValidationResult validate_tiled_gpu(std::size_t particle_count, std::size_t step_count,
                                    unsigned int block_size, float tolerance);

bool validate_ilp_precision(std::ostream& output, std::size_t particle_count, std::size_t step_count,
                            unsigned int block_size, float tolerance);

}  // namespace nbody
