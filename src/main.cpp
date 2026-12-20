#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "nbody/benchmark.hpp"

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
                  << "       nbody --benchmark [step_count] [repetitions]\n";
        return EXIT_FAILURE;
    }
}
