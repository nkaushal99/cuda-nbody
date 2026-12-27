#pragma once

#include <cuda_runtime.h>

namespace nbody {

enum class InverseDistance { precise, rsqrt, refined };

template<InverseDistance Method>
__device__ inline float inverse_distance_for(float distance_squared) {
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

}  // namespace nbody
