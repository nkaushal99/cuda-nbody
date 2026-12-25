#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "nbody/benchmark.hpp"
#include "nbody/cpu_reference.hpp"
#include "nbody/gpu_naive.hpp"
#include "nbody/validation.hpp"

namespace {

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

float parse_positive_float(const char* argument, const char* label) {
    try {
        const float parsed = std::stof(argument);
        if (parsed <= 0.0F) {
            throw std::invalid_argument("non-positive");
        }
        return parsed;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(label) + " must be a positive number");
    }
}

unsigned int parse_block_size(const char* argument) {
    const std::size_t parsed = parse_positive_size(argument, "block size");
    if (parsed > std::numeric_limits<unsigned int>::max()) {
        throw std::invalid_argument("block size is too large");
    }
    return static_cast<unsigned int>(parsed);
}

void print_gpu_result(const nbody::GpuRunResult& result, const std::size_t particle_count,
                      const std::size_t step_count, const unsigned int block_size, const char* label) {
    std::cout << label << " | particles=" << particle_count << " | steps=" << step_count
              << " | block_size=" << block_size << " | kernel_ms=" << result.kernel_milliseconds
              << " | checksum=" << nbody::state_checksum(result.particles) << '\n';
}

int run_gpu_command(const int argc, char* argv[], const bool tiled) {
    const std::size_t particle_count = argc > 2 ? parse_positive_size(argv[2], "particle count") : 1024;
    const std::size_t step_count = argc > 3 ? parse_positive_size(argv[3], "step count") : 10;
    const unsigned int block_size = argc > 4 ? parse_block_size(argv[4]) : 256U;
    if (argc > 5) {
        throw std::invalid_argument("too many GPU arguments");
    }
    const auto initial_particles = nbody::make_particles(particle_count);
    const nbody::GpuRunResult result = tiled
                                           ? nbody::run_tiled_gpu(initial_particles, step_count, block_size)
                                           : nbody::run_naive_gpu(initial_particles, step_count, block_size);
    print_gpu_result(result, particle_count, step_count, block_size, tiled ? "Tiled GPU" : "Naive GPU");
    return EXIT_SUCCESS;
}

int run_validation_command(const int argc, char* argv[], const bool tiled) {
    const std::size_t particle_count = argc > 2 ? parse_positive_size(argv[2], "particle count") : 256;
    const std::size_t step_count = argc > 3 ? parse_positive_size(argv[3], "step count") : 5;
    const unsigned int block_size = argc > 4 ? parse_block_size(argv[4]) : 256U;
    const float tolerance = argc > 5 ? parse_positive_float(argv[5], "tolerance") : 1.0e-3F;
    if (argc > 6) {
        throw std::invalid_argument("too many validation arguments");
    }
    const nbody::ValidationResult result = tiled
                                               ? nbody::validate_tiled_gpu(particle_count, step_count, block_size,
                                                                           tolerance)
                                               : nbody::validate_naive_gpu(particle_count, step_count, block_size,
                                                                           tolerance);
    std::cout << (tiled ? "Tiled GPU validation" : "GPU validation")
              << " | particles=" << particle_count << " | steps=" << step_count
              << " | max_position_error=" << result.max_position_error
              << " | max_velocity_error=" << result.max_velocity_error
              << " | tolerance=" << tolerance << " | result=" << (result.passed ? "PASS" : "FAIL") << '\n';
    return result.passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--benchmark") {
            const std::size_t step_count = argc > 2 ? parse_positive_size(argv[2], "step count") : 1;
            const std::size_t repetitions = argc > 3 ? parse_positive_size(argv[3], "repetitions") : 3;
            if (argc > 4) {
                throw std::invalid_argument("too many benchmark arguments");
            }
            nbody::run_benchmark(std::cout, step_count, repetitions);
            return EXIT_SUCCESS;
        }

        if (argc > 1 && std::string(argv[1]) == "--compare") {
            const std::size_t step_count = argc > 2 ? parse_positive_size(argv[2], "step count") : 1;
            const std::size_t repetitions = argc > 3 ? parse_positive_size(argv[3], "repetitions") : 5;
            const unsigned int block_size = argc > 4 ? parse_block_size(argv[4]) : 256U;
            if (argc > 5) {
                throw std::invalid_argument("too many comparison benchmark arguments");
            }
            nbody::run_comparison_benchmark(std::cout, step_count, repetitions, block_size);
            return EXIT_SUCCESS;
        }

        if (argc > 1 && std::string(argv[1]) == "--compare-gpu") {
            const std::size_t step_count = argc > 2 ? parse_positive_size(argv[2], "step count") : 3;
            const std::size_t repetitions = argc > 3 ? parse_positive_size(argv[3], "repetitions") : 21;
            const unsigned int block_size = argc > 4 ? parse_block_size(argv[4]) : 256U;
            if (argc > 5) {
                throw std::invalid_argument("too many GPU comparison benchmark arguments");
            }
            nbody::run_gpu_comparison_benchmark(std::cout, step_count, repetitions, block_size);
            return EXIT_SUCCESS;
        }

        if (argc > 1 && std::string(argv[1]) == "--gpu") {
            return run_gpu_command(argc, argv, false);
        }

        if (argc > 1 && std::string(argv[1]) == "--tiled") {
            return run_gpu_command(argc, argv, true);
        }

        if (argc > 1 && std::string(argv[1]) == "--validate") {
            return run_validation_command(argc, argv, false);
        }

        if (argc > 1 && std::string(argv[1]) == "--validate-tiled") {
            return run_validation_command(argc, argv, true);
        }

        const std::size_t particle_count = argc > 1 ? parse_positive_size(argv[1], "particle count") : 1024;
        const std::size_t step_count = argc > 2 ? parse_positive_size(argv[2], "step count") : 10;
        if (argc > 3) {
            throw std::invalid_argument("too many arguments");
        }

        nbody::print_result(std::cout, particle_count, step_count,
                            nbody::run_cpu(particle_count, step_count));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what()
                  << "\nUsage: nbody [particle_count] [step_count]\n"
                  << "       nbody --benchmark [step_count] [repetitions]\n"
                  << "       nbody --compare [step_count] [repetitions] [block_size]\n"
                  << "       nbody --compare-gpu [step_count] [repetitions] [block_size]\n"
                  << "       nbody --gpu [particle_count] [step_count] [block_size]\n"
                  << "       nbody --tiled [particle_count] [step_count] [block_size]\n"
                  << "       nbody --validate [particle_count] [step_count] [block_size] [tolerance]\n"
                  << "       nbody --validate-tiled [particle_count] [step_count] [block_size] [tolerance]\n";
        return EXIT_FAILURE;
    }
}
