#include "nbody/benchmark.hpp"

#include <algorithm>
#include <array>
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

namespace {

template<std::size_t VariantCount>
void run_interleaved_benchmark(std::ostream& output, std::size_t steps,
                               std::size_t repetitions, unsigned int block_size,
                               const std::array<GpuRunner, VariantCount>& runners,
                               const std::array<const char*, VariantCount>& names,
                               bool report_refined_speedup, bool report_float4_speedup = false) {
    constexpr std::size_t counts[]{1024, 4096, 16384, 32768};
    if (repetitions == 0) throw std::invalid_argument("repetitions must be positive");
    output << "particles,steps,block,kernel,min_ms,median_ms,max_ms,speedup_vs_naive,speedup_vs_tiled";
    if (report_refined_speedup) output << ",speedup_vs_naive_refined";
    if (report_float4_speedup) output << ",speedup_vs_float4_refined";
    output << '\n';
    output << std::fixed << std::setprecision(3);
    for (auto count : counts) {
        const auto initial = make_particles(count);
        std::array<std::vector<double>, VariantCount> samples;
        for (auto runner : runners) runner(initial, steps, block_size);
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            // Rotate the variant order to reduce clock/temperature bias.
            for (std::size_t offset = 0; offset < runners.size(); ++offset) {
                const auto i = (repetition + offset) % runners.size();
                const auto result = runners[i](initial, steps, block_size);
                if (!has_finite_state(result.particles)) {
                    throw std::runtime_error("non-finite GPU benchmark result");
                }
                samples[i].push_back(result.kernel_milliseconds);
            }
        }
        std::array<double, VariantCount> medians{};
        for (std::size_t i = 0; i < runners.size(); ++i) {
            std::sort(samples[i].begin(), samples[i].end());
            const auto middle = repetitions / 2;
            medians[i] = repetitions % 2 == 0
                ? (samples[i][middle - 1] + samples[i][middle]) / 2.0
                : samples[i][middle];
        }
        for (std::size_t i = 0; i < runners.size(); ++i) {
            output << count << ',' << steps << ',' << block_size << ',' << names[i] << ','
                   << samples[i].front() << ',' << medians[i] << ',' << samples[i].back() << ','
                   << medians[0] / medians[i] << ',' << medians[1] / medians[i];
            if (report_refined_speedup) output << ',' << medians[4] / medians[i];
            if (report_float4_speedup) output << ',' << medians[6] / medians[i];
            output << '\n';
        }
    }
}

}  // namespace

void run_rsqrt_benchmark(std::ostream& output, std::size_t steps,
                         std::size_t repetitions, unsigned int block_size) {
    constexpr std::array<GpuRunner, 6> runners{
        run_naive_gpu, run_tiled_gpu, run_naive_rsqrt_gpu, run_tiled_rsqrt_gpu,
        run_naive_refined_gpu, run_tiled_refined_gpu};
    constexpr std::array<const char*, 6> names{
        "naive", "tiled", "naive_rsqrt", "tiled_rsqrt", "naive_refined", "tiled_refined"};
    run_interleaved_benchmark(output, steps, repetitions, block_size, runners, names, false);
}

void run_refined_layout_benchmark(std::ostream& output, std::size_t steps,
                                  std::size_t repetitions, unsigned int block_size) {
    constexpr std::array<GpuRunner, 8> runners{
        run_naive_gpu, run_tiled_gpu, run_naive_rsqrt_gpu, run_tiled_rsqrt_gpu,
        run_naive_refined_gpu, run_tiled_refined_gpu, run_float4_refined_gpu, run_soa_refined_gpu};
    constexpr std::array<const char*, 8> names{
        "naive", "tiled", "naive_rsqrt", "tiled_rsqrt", "naive_refined", "tiled_refined",
        "float4_refined", "soa_refined"};
    run_interleaved_benchmark(output, steps, repetitions, block_size, runners, names, true);
}

void run_unroll_benchmark(std::ostream& output, std::size_t steps,
                          std::size_t repetitions, unsigned int block_size) {
    constexpr std::array<GpuRunner, 11> runners{
        run_naive_gpu, run_tiled_gpu, run_naive_rsqrt_gpu, run_tiled_rsqrt_gpu,
        run_naive_refined_gpu, run_tiled_refined_gpu, run_float4_refined_gpu, run_soa_refined_gpu,
        run_float4_unroll2_gpu, run_float4_unroll4_gpu, run_float4_unroll8_gpu};
    constexpr std::array<const char*, 11> names{
        "naive", "tiled", "naive_rsqrt", "tiled_rsqrt", "naive_refined", "tiled_refined",
        "float4_refined", "soa_refined", "float4_unroll2", "float4_unroll4", "float4_unroll8"};
    run_interleaved_benchmark(output, steps, repetitions, block_size, runners, names, true, true);
}

void run_ilp_benchmark(std::ostream& output, std::size_t steps,
                       std::size_t repetitions, unsigned int block_size) {
    constexpr std::array<GpuRunner, 14> runners{
        run_naive_gpu, run_tiled_gpu, run_naive_rsqrt_gpu, run_tiled_rsqrt_gpu,
        run_naive_refined_gpu, run_tiled_refined_gpu, run_float4_refined_gpu, run_soa_refined_gpu,
        run_float4_unroll2_gpu, run_float4_unroll4_gpu, run_float4_unroll8_gpu,
        run_float4_ilp2_gpu, run_float4_ilp4_gpu, run_float4_ilp8_gpu};
    constexpr std::array<const char*, 14> names{
        "naive", "tiled", "naive_rsqrt", "tiled_rsqrt", "naive_refined", "tiled_refined",
        "float4_refined", "soa_refined", "float4_unroll2", "float4_unroll4", "float4_unroll8",
        "float4_ilp2", "float4_ilp4", "float4_ilp8"};
    run_interleaved_benchmark(output, steps, repetitions, block_size, runners, names, true, true);
}

void run_block_size_benchmark(std::ostream& output, std::size_t steps,
                              std::size_t repetitions) {
    constexpr std::array<GpuRunner, 3> runners{
        run_naive_refined_gpu, run_float4_refined_gpu, run_soa_refined_gpu};
    constexpr std::array<const char*, 3> names{"naive_refined", "float4_refined", "soa_refined"};
    constexpr std::array<unsigned int, 4> blocks{64, 128, 256, 512};
    constexpr std::size_t counts[]{1024, 4096, 16384, 32768};
    constexpr std::size_t config_count = runners.size() * blocks.size();
    if (steps == 0 || repetitions == 0) {
        throw std::invalid_argument("steps and repetitions must be positive");
    }

    output << "particles,steps,kernel,block,min_ms,median_ms,max_ms,speedup_vs_256\n";
    output << std::fixed << std::setprecision(3);
    for (auto count : counts) {
        const auto initial = make_particles(count);
        std::array<std::vector<double>, config_count> samples;
        for (auto runner : runners) {
            for (auto block : blocks) {
                runner(initial, steps, block);
            }
        }
        // Rotate over all kernel/block pairs to distribute clock and thermal variation.
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            for (std::size_t offset = 0; offset < config_count; ++offset) {
                const auto config = (repetition + offset) % config_count;
                const auto kernel = config / blocks.size();
                const auto block = blocks[config % blocks.size()];
                const auto result = runners[kernel](initial, steps, block);
                if (!has_finite_state(result.particles)) {
                    throw std::runtime_error("non-finite block-size benchmark result");
                }
                samples[config].push_back(result.kernel_milliseconds);
            }
        }
        std::array<TimingStats, config_count> stats{};
        for (std::size_t config = 0; config < config_count; ++config) {
            auto& times = samples[config];
            std::sort(times.begin(), times.end());
            const auto middle = times.size() / 2;
            const double median_time = times.size() % 2 == 0
                ? (times[middle - 1] + times[middle]) / 2.0
                : times[middle];
            stats[config] = {times.front(), median_time, times.back()};
        }
        for (std::size_t kernel = 0; kernel < runners.size(); ++kernel) {
            const double baseline = stats[kernel * blocks.size() + 2].median_milliseconds;
            for (std::size_t block = 0; block < blocks.size(); ++block) {
                const auto& result = stats[kernel * blocks.size() + block];
                output << count << ',' << steps << ',' << names[kernel] << ',' << blocks[block]
                       << ',' << result.minimum_milliseconds << ',' << result.median_milliseconds
                       << ',' << result.maximum_milliseconds << ','
                       << baseline / result.median_milliseconds << '\n';
            }
        }
    }
}

}  // namespace nbody
