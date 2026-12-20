#include "nbody/benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include <vector>

#include "nbody/cpu_reference.hpp"

namespace nbody {

RunResult run_cpu(const std::size_t particle_count, const std::size_t step_count) {
    auto particles = make_particles(particle_count);
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t step = 0; step < step_count; ++step) {
        advance_cpu(particles);
    }
    const auto finish = std::chrono::steady_clock::now();

    if (!has_finite_state(particles)) {
        throw std::runtime_error("simulation produced a non-finite particle state");
    }

    const std::chrono::duration<double, std::milli> elapsed = finish - start;
    return RunResult{elapsed.count(), state_checksum(particles)};
}

void print_result(std::ostream& output, const std::size_t particle_count, const std::size_t step_count,
                  const RunResult& result) {
    const double interactions = static_cast<double>(particle_count) *
                                static_cast<double>(particle_count - 1) *
                                static_cast<double>(step_count);
    const double interactions_per_second = interactions / (result.elapsed_milliseconds / 1000.0);

    output << std::fixed << std::setprecision(3)
           << "CPU baseline | particles=" << particle_count << " | steps=" << step_count
           << " | elapsed_ms=" << result.elapsed_milliseconds
           << " | ms_per_step=" << result.elapsed_milliseconds / static_cast<double>(step_count)
           << " | interactions_per_second=" << interactions_per_second << '\n'
           << std::setprecision(6) << "checksum=" << result.checksum << " | validation=PASS\n";
}

void run_benchmark(std::ostream& output, const std::size_t step_count, const std::size_t repetitions) {
    constexpr std::size_t kParticleCounts[] = {1024, 4096, 16384, 32768};
    output << "CPU benchmark (median of " << repetitions << " run(s))\n";

    for (const std::size_t particle_count : kParticleCounts) {
        std::vector<double> samples;
        samples.reserve(repetitions);
        RunResult last_result{};
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            last_result = run_cpu(particle_count, step_count);
            samples.push_back(last_result.elapsed_milliseconds);
        }
        std::sort(samples.begin(), samples.end());
        print_result(output, particle_count, step_count,
                     RunResult{samples[samples.size() / 2], last_result.checksum});
    }
}

}  // namespace nbody
