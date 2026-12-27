#pragma once

#include <cstddef>
#include <iosfwd>

namespace nbody {

struct RunResult {
    double elapsed_milliseconds;
    double checksum;
};

RunResult run_cpu(std::size_t particle_count, std::size_t step_count);
void print_result(std::ostream& output, std::size_t particle_count, std::size_t step_count,
                  const RunResult& result);
void run_benchmark(std::ostream& output, std::size_t step_count, std::size_t repetitions);
void run_comparison_benchmark(std::ostream& output, std::size_t step_count,
                              std::size_t repetitions, unsigned int block_size);
void run_gpu_comparison_benchmark(std::ostream& output, std::size_t step_count,
                                  std::size_t repetitions, unsigned int block_size);
void run_rsqrt_benchmark(std::ostream& output, std::size_t step_count,
                         std::size_t repetitions, unsigned int block_size);
void run_refined_layout_benchmark(std::ostream& output, std::size_t step_count,
                                  std::size_t repetitions, unsigned int block_size);
void run_block_size_benchmark(std::ostream& output, std::size_t step_count,
                              std::size_t repetitions);
void run_unroll_benchmark(std::ostream& output, std::size_t step_count,
                          std::size_t repetitions, unsigned int block_size);
void run_ilp_benchmark(std::ostream& output, std::size_t step_count,
                       std::size_t repetitions, unsigned int block_size);

}  // namespace nbody
