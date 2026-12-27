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
#include "nbody/visualization.hpp"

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

int run_gpu_command(const int argc, char* argv[], nbody::GpuRunner runner, const char* label) {
    const std::size_t particle_count = argc > 2 ? parse_positive_size(argv[2], "particle count") : 1024;
    const std::size_t step_count = argc > 3 ? parse_positive_size(argv[3], "step count") : 10;
    const unsigned int block_size = argc > 4 ? parse_block_size(argv[4]) : 256U;
    if (argc > 5) {
        throw std::invalid_argument("too many GPU arguments");
    }
    const auto initial_particles = nbody::make_particles(particle_count);
    const nbody::GpuRunResult result = runner(initial_particles, step_count, block_size);
    print_gpu_result(result, particle_count, step_count, block_size, label);
    return EXIT_SUCCESS;
}

int run_validation_command(const int argc, char* argv[], nbody::GpuRunner runner, const char* label) {
    const std::size_t particle_count = argc > 2 ? parse_positive_size(argv[2], "particle count") : 256;
    const std::size_t step_count = argc > 3 ? parse_positive_size(argv[3], "step count") : 5;
    const unsigned int block_size = argc > 4 ? parse_block_size(argv[4]) : 256U;
    const float tolerance = argc > 5 ? parse_positive_float(argv[5], "tolerance") : 1.0e-3F;
    if (argc > 6) {
        throw std::invalid_argument("too many validation arguments");
    }
    const nbody::ValidationResult result =
        nbody::validate_gpu(particle_count, step_count, block_size, tolerance, runner);
    std::cout << label
              << " | particles=" << particle_count << " | steps=" << step_count
              << " | max_position_error=" << result.max_position_error
              << " | max_velocity_error=" << result.max_velocity_error
              << " | tolerance=" << tolerance << " | result=" << (result.passed ? "PASS" : "FAIL") << '\n';
    return result.passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--visualize") {
            const std::size_t particles = argc > 2 ? parse_positive_size(argv[2], "particle count") : 1024;
            const std::size_t steps = argc > 3 ? parse_positive_size(argv[3], "step count") : 4000;
            const std::size_t interval = argc > 4 ? parse_positive_size(argv[4], "frame interval") : 500;
            const unsigned int block = argc > 5 ? parse_block_size(argv[5]) : 512U;
            const char* directory = argc > 6 ? argv[6] : "results/generated/nbody-frames";
            const float extent = argc > 7 ? parse_positive_float(argv[7], "view half-extent") : 2.0F;
            const float timestep = argc > 8 ? parse_positive_float(argv[8], "timestep") : 0.0001F;
            if (argc > 9) {
                throw std::invalid_argument("too many visualization arguments");
            }
            nbody::render_simulation(std::cout, particles, steps, interval, block, directory, extent, timestep);
            return EXIT_SUCCESS;
        }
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

        if (argc > 1 && std::string(argv[1]) == "--tune-blocks") {
            const std::size_t steps = argc > 2 ? parse_positive_size(argv[2], "step count") : 3;
            const std::size_t repetitions = argc > 3 ? parse_positive_size(argv[3], "repetitions") : 24;
            if (argc > 4) {
                throw std::invalid_argument("too many block-size benchmark arguments");
            }
            nbody::run_block_size_benchmark(std::cout, steps, repetitions);
            return EXIT_SUCCESS;
        }
        if (argc > 1 && std::string(argv[1]) == "--compare-unroll") {
            const std::size_t steps = argc > 2 ? parse_positive_size(argv[2], "step count") : 3;
            const std::size_t repetitions = argc > 3 ? parse_positive_size(argv[3], "repetitions") : 22;
            const unsigned int block = argc > 4 ? parse_block_size(argv[4]) : 512U;
            if (argc > 5) {
                throw std::invalid_argument("too many unroll benchmark arguments");
            }
            nbody::run_unroll_benchmark(std::cout, steps, repetitions, block);
            return EXIT_SUCCESS;
        }
        if (argc > 1 && std::string(argv[1]) == "--compare-ilp") {
            const std::size_t steps = argc > 2 ? parse_positive_size(argv[2], "step count") : 3;
            const std::size_t repetitions = argc > 3 ? parse_positive_size(argv[3], "repetitions") : 28;
            const unsigned int block = argc > 4 ? parse_block_size(argv[4]) : 512U;
            if (argc > 5) {
                throw std::invalid_argument("too many ILP benchmark arguments");
            }
            nbody::run_ilp_benchmark(std::cout, steps, repetitions, block);
            return EXIT_SUCCESS;
        }
        if (argc > 1 && std::string(argv[1]) == "--validate-ilp-precision") {
            const std::size_t particles = argc > 2 ? parse_positive_size(argv[2], "particle count") : 256;
            const std::size_t steps = argc > 3 ? parse_positive_size(argv[3], "step count") : 5;
            const unsigned int block = argc > 4 ? parse_block_size(argv[4]) : 512U;
            const float tolerance = argc > 5 ? parse_positive_float(argv[5], "tolerance") : 1.0e-3F;
            if (argc > 6) {
                throw std::invalid_argument("too many precision validation arguments");
            }
            return nbody::validate_ilp_precision(std::cout, particles, steps, block, tolerance)
                ? EXIT_SUCCESS : EXIT_FAILURE;
        }

        if (argc > 1 && (std::string(argv[1]) == "--compare-gpu" ||
                         std::string(argv[1]) == "--compare-rsqrt" ||
                         std::string(argv[1]) == "--compare-layouts")) {
            const std::size_t step_count = argc > 2 ? parse_positive_size(argv[2], "step count") : 3;
            const std::size_t repetitions = argc > 3 ? parse_positive_size(argv[3], "repetitions") : 21;
            const unsigned int block_size = argc > 4 ? parse_block_size(argv[4]) : 256U;
            if (argc > 5) {
                throw std::invalid_argument("too many GPU comparison benchmark arguments");
            }
            if (std::string(argv[1]) == "--compare-rsqrt") {
                nbody::run_rsqrt_benchmark(std::cout, step_count, repetitions, block_size);
            } else if (std::string(argv[1]) == "--compare-layouts") {
                nbody::run_refined_layout_benchmark(std::cout, step_count, repetitions, block_size);
            } else {
                nbody::run_gpu_comparison_benchmark(std::cout, step_count, repetitions, block_size);
            }
            return EXIT_SUCCESS;
        }

        if (argc > 1 && std::string(argv[1]) == "--gpu") {
            return run_gpu_command(argc, argv, nbody::run_naive_gpu, "Naive GPU");
        }

        if (argc > 1 && std::string(argv[1]) == "--tiled") {
            return run_gpu_command(argc, argv, nbody::run_tiled_gpu, "Tiled GPU");
        }
        if (argc > 1 && std::string(argv[1]) == "--gpu-rsqrt") {
            return run_gpu_command(argc, argv, nbody::run_naive_rsqrt_gpu, "Naive rsqrt GPU");
        }
        if (argc > 1 && std::string(argv[1]) == "--tiled-rsqrt") {
            return run_gpu_command(argc, argv, nbody::run_tiled_rsqrt_gpu, "Tiled rsqrt GPU");
        }
        if (argc > 1 && std::string(argv[1]) == "--gpu-rsqrt-refined") {
            return run_gpu_command(argc, argv, nbody::run_naive_refined_gpu, "Naive refined rsqrt GPU");
        }
        if (argc > 1 && std::string(argv[1]) == "--tiled-rsqrt-refined") {
            return run_gpu_command(argc, argv, nbody::run_tiled_refined_gpu, "Tiled refined rsqrt GPU");
        }
        if (argc > 1 && std::string(argv[1]) == "--float4-refined") {
            return run_gpu_command(argc, argv, nbody::run_float4_refined_gpu, "Naive float4 refined GPU");
        }
        if (argc > 1 && std::string(argv[1]) == "--soa-refined") {
            return run_gpu_command(argc, argv, nbody::run_soa_refined_gpu, "Naive SoA refined GPU");
        }

        struct Float4Variant {
            const char* name;
            nbody::GpuRunner runner;
        };
        constexpr Float4Variant float4_variants[]{
            {"float4-unroll2", nbody::run_float4_unroll2_gpu},
            {"float4-unroll4", nbody::run_float4_unroll4_gpu},
            {"float4-unroll8", nbody::run_float4_unroll8_gpu},
            {"float4-ilp2", nbody::run_float4_ilp2_gpu},
            {"float4-ilp4", nbody::run_float4_ilp4_gpu},
            {"float4-ilp8", nbody::run_float4_ilp8_gpu}};
        if (argc > 1) {
            const std::string command = argv[1];
            for (const auto& variant : float4_variants) {
                if (command == std::string("--") + variant.name) {
                    return run_gpu_command(argc, argv, variant.runner, variant.name);
                }
                if (command == std::string("--validate-") + variant.name) {
                    return run_validation_command(argc, argv, variant.runner, variant.name);
                }
            }
        }

        if (argc > 1 && std::string(argv[1]) == "--validate") {
            return run_validation_command(argc, argv, nbody::run_naive_gpu, "GPU validation");
        }

        if (argc > 1 && std::string(argv[1]) == "--validate-tiled") {
            return run_validation_command(argc, argv, nbody::run_tiled_gpu, "Tiled GPU validation");
        }
        if (argc > 1 && std::string(argv[1]) == "--validate-rsqrt") {
            return run_validation_command(argc, argv, nbody::run_naive_rsqrt_gpu, "Naive rsqrt validation");
        }
        if (argc > 1 && std::string(argv[1]) == "--validate-tiled-rsqrt") {
            return run_validation_command(argc, argv, nbody::run_tiled_rsqrt_gpu, "Tiled rsqrt validation");
        }
        if (argc > 1 && std::string(argv[1]) == "--validate-rsqrt-refined") {
            return run_validation_command(argc, argv, nbody::run_naive_refined_gpu, "Naive refined rsqrt validation");
        }
        if (argc > 1 && std::string(argv[1]) == "--validate-tiled-rsqrt-refined") {
            return run_validation_command(argc, argv, nbody::run_tiled_refined_gpu, "Tiled refined rsqrt validation");
        }
        if (argc > 1 && std::string(argv[1]) == "--validate-float4-refined") {
            return run_validation_command(argc, argv, nbody::run_float4_refined_gpu, "Naive float4 refined validation");
        }
        if (argc > 1 && std::string(argv[1]) == "--validate-soa-refined") {
            return run_validation_command(argc, argv, nbody::run_soa_refined_gpu, "Naive SoA refined validation");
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
                  << "       nbody --visualize [particle_count] [step_count] [frame_interval] [block_size] [directory] [view_half_extent] [timestep]\n"
                  << "       nbody --benchmark [step_count] [repetitions]\n"
                  << "       nbody --compare [step_count] [repetitions] [block_size]\n"
                  << "       nbody --compare-gpu [step_count] [repetitions] [block_size]\n"
                  << "       nbody --compare-rsqrt [step_count] [repetitions] [block_size]\n"
                  << "       nbody --compare-layouts [step_count] [repetitions] [block_size]\n"
                  << "       nbody --tune-blocks [step_count] [repetitions]\n"
                  << "       nbody --compare-unroll [step_count] [repetitions] [block_size]\n"
                  << "       nbody --compare-ilp [step_count] [repetitions] [block_size]\n"
                  << "       nbody --validate-ilp-precision [particle_count] [step_count] [block_size] [tolerance]\n"
                  << "       nbody --float4-unroll2|--float4-unroll4|--float4-unroll8 [particle_count] [step_count] [block_size]\n"
                  << "       nbody --validate-float4-unroll2|--validate-float4-unroll4|--validate-float4-unroll8 [particle_count] [step_count] [block_size] [tolerance]\n"
                  << "       nbody --float4-ilp2|--float4-ilp4|--float4-ilp8 [particle_count] [step_count] [block_size]\n"
                  << "       nbody --validate-float4-ilp2|--validate-float4-ilp4|--validate-float4-ilp8 [particle_count] [step_count] [block_size] [tolerance]\n"
                  << "       nbody --gpu [particle_count] [step_count] [block_size]\n"
                  << "       nbody --tiled [particle_count] [step_count] [block_size]\n"
                  << "       nbody --validate [particle_count] [step_count] [block_size] [tolerance]\n"
                  << "       nbody --validate-tiled [particle_count] [step_count] [block_size] [tolerance]\n"
                  << "       nbody --gpu-rsqrt|--tiled-rsqrt [particle_count] [step_count] [block_size]\n"
                  << "       nbody --gpu-rsqrt-refined|--tiled-rsqrt-refined [particle_count] [step_count] [block_size]\n"
                  << "       nbody --validate-rsqrt-refined|--validate-tiled-rsqrt-refined [particle_count] [step_count] [block_size] [tolerance]\n"
                  << "       nbody --float4-refined|--soa-refined [particle_count] [step_count] [block_size]\n"
                  << "       nbody --validate-float4-refined|--validate-soa-refined [particle_count] [step_count] [block_size] [tolerance]\n"
                  << "       nbody --validate-rsqrt|--validate-tiled-rsqrt [particle_count] [step_count] [block_size] [tolerance]\n";
        return EXIT_FAILURE;
    }
}
