#include "nbody/benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include <utility>
#include <vector>

#include "nbody/cpu_reference.hpp"
#include "nbody/gpu_naive.hpp"

namespace nbody {
namespace {

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

double median_cpu_milliseconds(const std::size_t particle_count, const std::size_t step_count,
                               const std::size_t repetitions) {
    run_cpu(particle_count, step_count);
    std::vector<double> samples;
    samples.reserve(repetitions);
    for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
        samples.push_back(run_cpu(particle_count, step_count).elapsed_milliseconds);
    }
    return median(std::move(samples));
}

using GpuRunner = GpuRunResult (*)(const std::vector<Particle>&, std::size_t, unsigned int);

struct TimingStats {
    double minimum_milliseconds;
    double median_milliseconds;
    double maximum_milliseconds;
};

TimingStats gpu_timing_stats(const GpuRunner runner, const std::vector<Particle>& initial_particles,
                             const std::size_t step_count, const std::size_t repetitions,
                             const unsigned int block_size) {
    runner(initial_particles, step_count, block_size);
    std::vector<double> samples;
    samples.reserve(repetitions);
    for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
        samples.push_back(runner(initial_particles, step_count, block_size).kernel_milliseconds);
    }
    std::sort(samples.begin(), samples.end());
    return TimingStats{samples.front(), samples[samples.size() / 2], samples.back()};
}

}  // namespace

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
        print_result(output, particle_count, step_count,
                     RunResult{median(std::move(samples)), last_result.checksum});
    }
}

void run_comparison_benchmark(std::ostream& output, const std::size_t step_count,
                              const std::size_t repetitions, const unsigned int block_size) {
    constexpr std::size_t kParticleCounts[] = {1024, 4096, 16384, 32768};
    output << "N-body comparison benchmark; median of " << repetitions << " timed run(s) after one warm-up\n"
           << "particles,steps,cpu_ms,naive_gpu_kernel_ms,tiled_gpu_kernel_ms,naive_speedup,"
              "tiled_speedup,tiled_vs_naive\n";
    output << std::fixed << std::setprecision(3);

    for (const std::size_t particle_count : kParticleCounts) {
        const double cpu_milliseconds = median_cpu_milliseconds(particle_count, step_count, repetitions);
        const std::vector<Particle> initial_particles = make_particles(particle_count);
        const TimingStats naive = gpu_timing_stats(
            run_naive_gpu, initial_particles, step_count, repetitions, block_size);
        const TimingStats tiled = gpu_timing_stats(
            run_tiled_gpu, initial_particles, step_count, repetitions, block_size);

        output << particle_count << ',' << step_count << ',' << cpu_milliseconds << ','
               << naive.median_milliseconds << ',' << tiled.median_milliseconds << ','
               << cpu_milliseconds / naive.median_milliseconds << ','
               << cpu_milliseconds / tiled.median_milliseconds << ','
               << naive.median_milliseconds / tiled.median_milliseconds << '\n';
    }
}

void run_gpu_comparison_benchmark(std::ostream& output, const std::size_t step_count,
                                  const std::size_t repetitions, const unsigned int block_size) {
    constexpr std::size_t kParticleCounts[] = {16384, 32768};
    output << "GPU-only comparison benchmark; min/median/max of " << repetitions
           << " timed run(s) after one warm-up\n"
           << "particles,steps,naive_min_ms,naive_median_ms,naive_max_ms,tiled_min_ms,"
              "tiled_median_ms,tiled_max_ms,tiled_vs_naive\n";
    output << std::fixed << std::setprecision(3);

    for (const std::size_t particle_count : kParticleCounts) {
        const std::vector<Particle> initial_particles = make_particles(particle_count);
        const TimingStats naive = gpu_timing_stats(
            run_naive_gpu, initial_particles, step_count, repetitions, block_size);
        const TimingStats tiled = gpu_timing_stats(
            run_tiled_gpu, initial_particles, step_count, repetitions, block_size);

        output << particle_count << ',' << step_count << ',' << naive.minimum_milliseconds << ','
               << naive.median_milliseconds << ',' << naive.maximum_milliseconds << ','
               << tiled.minimum_milliseconds << ',' << tiled.median_milliseconds << ','
               << tiled.maximum_milliseconds << ','
               << naive.median_milliseconds / tiled.median_milliseconds << '\n';
    }
}

}  // namespace nbody
