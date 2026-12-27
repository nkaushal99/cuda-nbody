#include "nbody/gpu_naive.hpp"
#include "nbody/physics.hpp"
#include "inverse_distance.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nbody {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template<class T>
class Buffer {
public:
    explicit Buffer(std::size_t count) {
        check(cudaMalloc(&data, count * sizeof(T)), "cudaMalloc");
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* data = nullptr;
};

class Event {
public:
    Event() { check(cudaEventCreate(&value), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t value = nullptr;
};

// Two aligned float4 planes: positions and velocities.
struct Float4Layout {
    using Storage = float4;
    static constexpr std::size_t planes = 2;

    __host__ __device__ static Particle load(const Storage* data, std::size_t i, std::size_t stride) {
        const float4 p = data[i];
        const float4 v = data[stride + i];
        return {p.x, p.y, p.z, v.x, v.y, v.z};
    }

    __host__ __device__ static void store(Storage* data, std::size_t i, std::size_t stride, Particle p) {
        data[i] = make_float4(p.x, p.y, p.z, 0.0F);
        data[stride + i] = make_float4(p.vx, p.vy, p.vz, 0.0F);
    }

    __device__ static float3 position(const Storage* data, std::size_t i, std::size_t) {
        const float4 p = data[i];
        return make_float3(p.x, p.y, p.z);
    }
};

// Six scalar planes: x, y, z, vx, vy, vz.
struct SoALayout {
    using Storage = float;
    static constexpr std::size_t planes = 6;

    __host__ __device__ static Particle load(const Storage* data, std::size_t i, std::size_t stride) {
        return {data[i], data[stride + i], data[2 * stride + i],
                data[3 * stride + i], data[4 * stride + i], data[5 * stride + i]};
    }

    __host__ __device__ static void store(Storage* data, std::size_t i, std::size_t stride, Particle p) {
        data[i] = p.x;
        data[stride + i] = p.y;
        data[2 * stride + i] = p.z;
        data[3 * stride + i] = p.vx;
        data[4 * stride + i] = p.vy;
        data[5 * stride + i] = p.vz;
    }

    __device__ static float3 position(const Storage* data, std::size_t i, std::size_t stride) {
        return make_float3(data[i], data[stride + i], data[2 * stride + i]);
    }
};

template<class Layout>
__device__ __forceinline__ void advance_layout_particle(const typename Layout::Storage* current,
                                                   typename Layout::Storage* next,
                                                   std::size_t count, std::size_t stride, float timestep) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }

    Particle particle = Layout::load(current, i, stride);
    float ax = 0.0F;
    float ay = 0.0F;
    float az = 0.0F;
    for (std::size_t j = 0; j < count; ++j) {
        if (i == j) {
            continue;
        }
        const float3 source = Layout::position(current, j, stride);
        const float dx = source.x - particle.x;
        const float dy = source.y - particle.y;
        const float dz = source.z - particle.z;
        const float distance_squared = dx * dx + dy * dy + dz * dz + physics::kSoftening;
        const float inverse_distance = inverse_distance_for<InverseDistance::refined>(distance_squared);
        const float inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance;
        ax += dx * inverse_distance_cubed;
        ay += dy * inverse_distance_cubed;
        az += dz * inverse_distance_cubed;
    }

    particle.vx += timestep * ax;
    particle.vy += timestep * ay;
    particle.vz += timestep * az;
    particle.x += timestep * particle.vx;
    particle.y += timestep * particle.vy;
    particle.z += timestep * particle.vz;
    Layout::store(next, i, stride, particle);
}

template<class Layout>
__global__ void advance_naive_layout_refined_kernel(const typename Layout::Storage* current,
                                                   typename Layout::Storage* next,
                                                   std::size_t count, std::size_t stride) {
    advance_layout_particle<Layout>(current, next, count, stride, physics::kTimeStep);
}

__global__ void advance_float4_visualization_kernel(const float4* current, float4* next,
                                                    std::size_t count, std::size_t stride, float timestep) {
    advance_layout_particle<Float4Layout>(current, next, count, stride, timestep);
}

// Keep the automatic-unroll baseline above intact for a controlled comparison.
// The explicit variants retain one accumulator per coordinate and the same j order.
template<int Unroll>
__global__ void advance_float4_unrolled_kernel(const float4* current, float4* next,
                                               std::size_t count, std::size_t stride) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }

    Particle particle = Float4Layout::load(current, i, stride);
    float ax = 0.0F;
    float ay = 0.0F;
    float az = 0.0F;
    #pragma unroll Unroll
    for (std::size_t j = 0; j < count; ++j) {
        if (i == j) {
            continue;
        }
        const float3 source = Float4Layout::position(current, j, stride);
        const float dx = source.x - particle.x;
        const float dy = source.y - particle.y;
        const float dz = source.z - particle.z;
        const float distance_squared = dx * dx + dy * dy + dz * dz + physics::kSoftening;
        const float inverse_distance = inverse_distance_for<InverseDistance::refined>(distance_squared);
        const float inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance;
        ax += dx * inverse_distance_cubed;
        ay += dy * inverse_distance_cubed;
        az += dz * inverse_distance_cubed;
    }

    particle.vx += physics::kTimeStep * ax;
    particle.vy += physics::kTimeStep * ay;
    particle.vz += physics::kTimeStep * az;
    particle.x += physics::kTimeStep * particle.vx;
    particle.y += physics::kTimeStep * particle.vy;
    particle.z += physics::kTimeStep * particle.vz;
    Float4Layout::store(next, i, stride, particle);
}

__device__ __forceinline__ void accumulate_float4_interaction(const float4* current, std::size_t j,
                                                               const Particle& particle, float3& sum) {
    const float4 source = current[j];
    const float dx = source.x - particle.x;
    const float dy = source.y - particle.y;
    const float dz = source.z - particle.z;
    const float distance_squared = dx * dx + dy * dy + dz * dz + physics::kSoftening;
    const float inverse_distance = inverse_distance_for<InverseDistance::refined>(distance_squared);
    const float inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance;
    sum.x += dx * inverse_distance_cubed;
    sum.y += dy * inverse_distance_cubed;
    sum.z += dz * inverse_distance_cubed;
}

template<int AccumulatorCount>
__device__ __forceinline__ void accumulate_float4_groups(const float4* current, std::size_t begin,
                                                         std::size_t end, const Particle& particle,
                                                         float3 (&sums)[AccumulatorCount]) {
    #pragma unroll 1
    for (std::size_t start = begin; start < end; start += AccumulatorCount) {
        #pragma unroll
        for (int lane = 0; lane < AccumulatorCount; ++lane) {
            accumulate_float4_interaction(current, start + lane, particle, sums[lane]);
        }
    }
}

template<int AccumulatorCount>
__global__ void advance_float4_ilp_kernel(const float4* current, float4* next,
                                         std::size_t count, std::size_t stride) {
    static_assert(AccumulatorCount == 2 || AccumulatorCount == 4 || AccumulatorCount == 8);
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }

    Particle particle = Float4Layout::load(current, i, stride);
    float3 sums[AccumulatorCount]{};
    const std::size_t full_count = count - count % AccumulatorCount;

    // Split around the group containing i. Only that group needs the self check.
    // The other groups have a branch-free, fully unrolled interaction body.
    const std::size_t self_group = i - i % AccumulatorCount;
    accumulate_float4_groups(current, 0, self_group, particle, sums);
    if (self_group < full_count) {
        #pragma unroll
        for (int lane = 0; lane < AccumulatorCount; ++lane) {
            const std::size_t j = self_group + lane;
            if (i != j) {
                accumulate_float4_interaction(current, j, particle, sums[lane]);
            }
        }
        accumulate_float4_groups(current, self_group + AccumulatorCount, full_count, particle, sums);
    }

    #pragma unroll
    for (int lane = 0; lane < AccumulatorCount; ++lane) {
        const std::size_t j = full_count + lane;
        if (j < count && i != j) {
            accumulate_float4_interaction(current, j, particle, sums[lane]);
        }
    }

    // Pairwise reduction after all interactions, preserving the independent chains
    // inside the hot loop and reducing the depth of the final summation.
    #pragma unroll
    for (int width = AccumulatorCount / 2; width > 0; width /= 2) {
        #pragma unroll
        for (int lane = 0; lane < width; ++lane) {
            sums[lane].x += sums[lane + width].x;
            sums[lane].y += sums[lane + width].y;
            sums[lane].z += sums[lane + width].z;
        }
    }

    const float3 acceleration = sums[0];
    particle.vx += physics::kTimeStep * acceleration.x;
    particle.vy += physics::kTimeStep * acceleration.y;
    particle.vz += physics::kTimeStep * acceleration.z;
    particle.x += physics::kTimeStep * particle.vx;
    particle.y += physics::kTimeStep * particle.vy;
    particle.z += physics::kTimeStep * particle.vz;
    Float4Layout::store(next, i, stride, particle);
}

template<class Layout, int Unroll = 0, bool IndependentAccumulators = false, bool CustomTimeStep = false>
GpuRunResult run_layout(const std::vector<Particle>& initial, std::size_t steps, unsigned int block,
                        float timestep = physics::kTimeStep) {
    using T = typename Layout::Storage;
    if (initial.empty() || steps == 0 || block == 0) {
        throw std::invalid_argument("particles, steps and block size must be positive");
    }
    int device = 0;
    cudaDeviceProp properties{};
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    if (block > static_cast<unsigned int>(properties.maxThreadsPerBlock)) {
        throw std::invalid_argument("block size exceeds device limit");
    }
    const std::size_t count = initial.size();
    const std::size_t grid = (count - 1) / block + 1;
    if (grid > static_cast<std::size_t>(properties.maxGridSize[0])) {
        throw std::invalid_argument("grid size exceeds device limit");
    }
    // Pad each plane to a 32-element boundary even for non-multiple particle counts.
    if (count > std::numeric_limits<std::size_t>::max() - 31) {
        throw std::length_error("particle count too large");
    }
    const std::size_t stride = (count + 31) / 32 * 32;
    if (stride > std::numeric_limits<std::size_t>::max() / (Layout::planes * sizeof(T))) {
        throw std::length_error("particle allocation too large");
    }
    const std::size_t elements = stride * Layout::planes;
    std::vector<T> host(elements);
    for (std::size_t i = 0; i < count; ++i) {
        Layout::store(host.data(), i, stride, initial[i]);
    }
    Buffer<T> first(elements), second(elements);
    T* current = first.data;
    T* next = second.data;
    check(cudaMemcpy(current, host.data(), elements * sizeof(T), cudaMemcpyHostToDevice), "initial copy");
    Event start, stop;
    check(cudaEventRecord(start.value), "start event");
    for (std::size_t step = 0; step < steps; ++step) {
        if constexpr (CustomTimeStep) {
            advance_float4_visualization_kernel<<<static_cast<unsigned int>(grid), block>>>(
                current, next, count, stride, timestep);
        } else if constexpr (IndependentAccumulators) {
            advance_float4_ilp_kernel<Unroll><<<static_cast<unsigned int>(grid), block>>>(
                current, next, count, stride);
        } else if constexpr (Unroll == 0) {
            advance_naive_layout_refined_kernel<Layout><<<static_cast<unsigned int>(grid), block>>>(
                current, next, count, stride);
        } else {
            advance_float4_unrolled_kernel<Unroll><<<static_cast<unsigned int>(grid), block>>>(
                current, next, count, stride);
        }
        check(cudaGetLastError(), "launch layout kernel");
        std::swap(current, next);
    }
    check(cudaEventRecord(stop.value), "stop event");
    check(cudaEventSynchronize(stop.value), "synchronize layout kernel");
    float milliseconds = 0.0F;
    check(cudaEventElapsedTime(&milliseconds, start.value, stop.value), "elapsed time");
    check(cudaMemcpy(host.data(), current, elements * sizeof(T), cudaMemcpyDeviceToHost), "final copy");
    std::vector<Particle> final(count);
    for (std::size_t i = 0; i < count; ++i) {
        final[i] = Layout::load(host.data(), i, stride);
    }
    return {std::move(final), milliseconds};
}

}  // namespace

GpuRunResult run_float4_refined_gpu(const std::vector<Particle>& initial, std::size_t steps, unsigned int block) {
    return run_layout<Float4Layout>(initial, steps, block);
}

GpuRunResult run_float4_refined_gpu_with_timestep(const std::vector<Particle>& initial, std::size_t steps,
                                                 unsigned int block, float timestep) {
    if (!std::isfinite(timestep) || timestep <= 0.0F) {
        throw std::invalid_argument("timestep must be positive and finite");
    }
    if (timestep == physics::kTimeStep) {
        return run_float4_refined_gpu(initial, steps, block);
    }
    return run_layout<Float4Layout, 0, false, true>(initial, steps, block, timestep);
}

GpuRunResult run_soa_refined_gpu(const std::vector<Particle>& initial, std::size_t steps, unsigned int block) {
    return run_layout<SoALayout>(initial, steps, block);
}

GpuRunResult run_float4_unroll2_gpu(const std::vector<Particle>& initial, std::size_t steps, unsigned int block) {
    return run_layout<Float4Layout, 2>(initial, steps, block);
}

GpuRunResult run_float4_unroll4_gpu(const std::vector<Particle>& initial, std::size_t steps, unsigned int block) {
    return run_layout<Float4Layout, 4>(initial, steps, block);
}

GpuRunResult run_float4_unroll8_gpu(const std::vector<Particle>& initial, std::size_t steps, unsigned int block) {
    return run_layout<Float4Layout, 8>(initial, steps, block);
}

GpuRunResult run_float4_ilp2_gpu(const std::vector<Particle>& initial, std::size_t steps, unsigned int block) {
    return run_layout<Float4Layout, 2, true>(initial, steps, block);
}

GpuRunResult run_float4_ilp4_gpu(const std::vector<Particle>& initial, std::size_t steps, unsigned int block) {
    return run_layout<Float4Layout, 4, true>(initial, steps, block);
}

GpuRunResult run_float4_ilp8_gpu(const std::vector<Particle>& initial, std::size_t steps, unsigned int block) {
    return run_layout<Float4Layout, 8, true>(initial, steps, block);
}

}  // namespace nbody
