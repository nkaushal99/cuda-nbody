#include "nbody/gpu_naive.hpp"

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <utility>

#include "nbody/physics.hpp"

namespace nbody {
namespace {

void check_cuda(const cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        std::ostringstream message;
        message << context << ": " << cudaGetErrorString(status);
        throw std::runtime_error(message.str());
    }
}

class DeviceParticleBuffer {
public:
    explicit DeviceParticleBuffer(const std::size_t count) {
        check_cuda(cudaMalloc(&data_, count * sizeof(Particle)), "allocating GPU particle buffer");
    }

    ~DeviceParticleBuffer() {
        cudaFree(data_);
    }

    DeviceParticleBuffer(const DeviceParticleBuffer&) = delete;
    DeviceParticleBuffer& operator=(const DeviceParticleBuffer&) = delete;

    Particle* get() const {
        return data_;
    }

private:
    Particle* data_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() {
        check_cuda(cudaEventCreate(&event_), "creating CUDA event");
    }

    ~CudaEvent() {
        cudaEventDestroy(event_);
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    cudaEvent_t get() const {
        return event_;
    }

private:
    cudaEvent_t event_ = nullptr;
};

enum class InverseDistance { precise, rsqrt, refined };

template<InverseDistance Method>
__device__ float inverse_distance_for(float distance_squared) {
    if constexpr (Method == InverseDistance::precise) {
        return 1.0F / sqrtf(distance_squared);
    } else {
        const float inverse = rsqrtf(distance_squared);
        if constexpr (Method == InverseDistance::refined) {
            const float residual = fmaf(-distance_squared, inverse * inverse, 1.0F);
            return fmaf(0.5F * inverse, residual, inverse);
        }
        return inverse;
    }
}

template<InverseDistance Method>
__global__ void advance_naive_kernel(const Particle* current, Particle* next, const std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }

    const Particle particle = current[i];
    float ax = 0.0F;
    float ay = 0.0F;
    float az = 0.0F;

    for (std::size_t j = 0; j < count; ++j) {
        if (i == j) {
            continue;
        }

        const float dx = current[j].x - particle.x;
        const float dy = current[j].y - particle.y;
        const float dz = current[j].z - particle.z;
        const float distance_squared = dx * dx + dy * dy + dz * dz + physics::kSoftening;
        const float inverse_distance = inverse_distance_for<Method>(distance_squared);
        const float inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance;

        ax += dx * inverse_distance_cubed;
        ay += dy * inverse_distance_cubed;
        az += dz * inverse_distance_cubed;
    }

    Particle updated = particle;
    updated.vx += physics::kTimeStep * ax;
    updated.vy += physics::kTimeStep * ay;
    updated.vz += physics::kTimeStep * az;
    updated.x += physics::kTimeStep * updated.vx;
    updated.y += physics::kTimeStep * updated.vy;
    updated.z += physics::kTimeStep * updated.vz;
    next[i] = updated;
}

template<InverseDistance Method>
__global__ void advance_tiled_kernel(const Particle* current, Particle* next, const std::size_t count) {
    extern __shared__ Particle tile[];

    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active = i < count;
    Particle particle{};
    if (active) {
        particle = current[i];
    }

    float ax = 0.0F;
    float ay = 0.0F;
    float az = 0.0F;
    for (std::size_t tile_start = 0; tile_start < count; tile_start += blockDim.x) {
        const std::size_t source_index = tile_start + threadIdx.x;
        if (source_index < count) {
            tile[threadIdx.x] = current[source_index];
        }
        __syncthreads();

        const std::size_t remaining = count - tile_start;
        const std::size_t tile_count = remaining < static_cast<std::size_t>(blockDim.x)
                                           ? remaining
                                           : static_cast<std::size_t>(blockDim.x);
        if (active) {
            for (std::size_t tile_index = 0; tile_index < tile_count; ++tile_index) {
                if (i == tile_start + tile_index) {
                    continue;
                }

                const Particle source = tile[tile_index];
                const float dx = source.x - particle.x;
                const float dy = source.y - particle.y;
                const float dz = source.z - particle.z;
                const float distance_squared = dx * dx + dy * dy + dz * dz + physics::kSoftening;
                const float inverse_distance = inverse_distance_for<Method>(distance_squared);
                const float inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance;

                ax += dx * inverse_distance_cubed;
                ay += dy * inverse_distance_cubed;
                az += dz * inverse_distance_cubed;
            }
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }

    Particle updated = particle;
    updated.vx += physics::kTimeStep * ax;
    updated.vy += physics::kTimeStep * ay;
    updated.vz += physics::kTimeStep * az;
    updated.x += physics::kTimeStep * updated.vx;
    updated.y += physics::kTimeStep * updated.vy;
    updated.z += physics::kTimeStep * updated.vz;
    next[i] = updated;
}

enum class KernelKind { naive, tiled, naive_rsqrt, tiled_rsqrt, naive_refined, tiled_refined };

GpuRunResult run_gpu(const std::vector<Particle>& initial_particles, const std::size_t step_count,
                     const unsigned int block_size, const KernelKind kernel_kind) {
    if (initial_particles.empty()) {
        throw std::invalid_argument("GPU simulation requires at least one particle");
    }
    if (step_count == 0) {
        throw std::invalid_argument("GPU simulation requires at least one step");
    }
    if (block_size == 0) {
        throw std::invalid_argument("block size must be positive");
    }

    int device = 0;
    check_cuda(cudaGetDevice(&device), "selecting CUDA device");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "querying CUDA device properties");
    if (block_size > static_cast<unsigned int>(properties.maxThreadsPerBlock)) {
        throw std::invalid_argument("block size exceeds this GPU's maximum threads per block");
    }
    const std::size_t shared_bytes = static_cast<std::size_t>(block_size) * sizeof(Particle);
    if ((kernel_kind == KernelKind::tiled || kernel_kind == KernelKind::tiled_rsqrt ||
         kernel_kind == KernelKind::tiled_refined) &&
        shared_bytes > properties.sharedMemPerBlock) {
        throw std::invalid_argument("tile does not fit in this GPU's shared memory per block");
    }

    const std::size_t count = initial_particles.size();
    const unsigned int grid_size = static_cast<unsigned int>((count + block_size - 1) / block_size);
    DeviceParticleBuffer current(count);
    DeviceParticleBuffer next(count);
    check_cuda(cudaMemcpy(current.get(), initial_particles.data(), count * sizeof(Particle),
                          cudaMemcpyHostToDevice),
               "copying initial particles to GPU");

    Particle* current_particles = current.get();
    Particle* next_particles = next.get();
    CudaEvent start;
    CudaEvent stop;
    check_cuda(cudaEventRecord(start.get()), "recording GPU start event");
    for (std::size_t step = 0; step < step_count; ++step) {
        if (kernel_kind == KernelKind::naive) {
            advance_naive_kernel<InverseDistance::precise><<<grid_size, block_size>>>(current_particles, next_particles, count);
        } else if (kernel_kind == KernelKind::naive_rsqrt) {
            advance_naive_kernel<InverseDistance::rsqrt><<<grid_size, block_size>>>(current_particles, next_particles, count);
        } else if (kernel_kind == KernelKind::tiled_rsqrt) {
            advance_tiled_kernel<InverseDistance::rsqrt><<<grid_size, block_size, shared_bytes>>>(current_particles, next_particles, count);
        } else if (kernel_kind == KernelKind::naive_refined) {
            advance_naive_kernel<InverseDistance::refined><<<grid_size, block_size>>>(current_particles, next_particles, count);
        } else if (kernel_kind == KernelKind::tiled_refined) {
            advance_tiled_kernel<InverseDistance::refined><<<grid_size, block_size, shared_bytes>>>(current_particles, next_particles, count);
        } else {
            advance_tiled_kernel<InverseDistance::precise><<<grid_size, block_size, shared_bytes>>>(current_particles, next_particles, count);
        }
        check_cuda(cudaGetLastError(), "launching N-body kernel");
        std::swap(current_particles, next_particles);
    }
    check_cuda(cudaEventRecord(stop.get()), "recording GPU stop event");
    check_cuda(cudaEventSynchronize(stop.get()), "waiting for GPU simulation");

    float kernel_milliseconds = 0.0F;
    check_cuda(cudaEventElapsedTime(&kernel_milliseconds, start.get(), stop.get()), "reading GPU elapsed time");

    std::vector<Particle> particles(count);
    check_cuda(cudaMemcpy(particles.data(), current_particles, count * sizeof(Particle), cudaMemcpyDeviceToHost),
               "copying final particles from GPU");
    return GpuRunResult{std::move(particles), kernel_milliseconds};
}

}  // namespace

GpuRunResult run_naive_gpu(const std::vector<Particle>& initial_particles, const std::size_t step_count,
                           const unsigned int block_size) {
    return run_gpu(initial_particles, step_count, block_size, KernelKind::naive);
}

GpuRunResult run_tiled_gpu(const std::vector<Particle>& initial_particles, const std::size_t step_count,
                           const unsigned int block_size) {
    return run_gpu(initial_particles, step_count, block_size, KernelKind::tiled);
}

GpuRunResult run_naive_rsqrt_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                unsigned int block_size) {
    return run_gpu(initial_particles, steps, block_size, KernelKind::naive_rsqrt);
}

GpuRunResult run_tiled_rsqrt_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                unsigned int block_size) {
    return run_gpu(initial_particles, steps, block_size, KernelKind::tiled_rsqrt);
}

GpuRunResult run_naive_refined_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                  unsigned int block_size) {
    return run_gpu(initial_particles, steps, block_size, KernelKind::naive_refined);
}

GpuRunResult run_tiled_refined_gpu(const std::vector<Particle>& initial_particles, std::size_t steps,
                                  unsigned int block_size) {
    return run_gpu(initial_particles, steps, block_size, KernelKind::tiled_refined);
}

}  // namespace nbody
