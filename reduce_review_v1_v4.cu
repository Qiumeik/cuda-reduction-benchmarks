#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 128;
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;

__global__ void reduce_v1(const int* input, int* output) {
    __shared__ int sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    sdata[tid] = input[tid] + input[tid + BLOCK_SIZE];
    __syncthreads();

    for (int s = 1; s < BLOCK_SIZE; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *output = sdata[0];
    }
}

__global__ void reduce_v2(const int* input, int* output) {
    __shared__ int sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    sdata[tid] = input[tid] + input[tid + BLOCK_SIZE];
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s /= 2) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *output = sdata[0];
    }
}

__device__ int warpReduceSum(int val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void reduce_v3(const int* input, int* output) {
    __shared__ int sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    sdata[tid] = input[tid] + input[tid + BLOCK_SIZE];
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > WARP_SIZE; s /= 2) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid < WARP_SIZE) {
        // 共享内存里的 64 格交给第一个 warp。
        int val = sdata[tid] + sdata[tid + WARP_SIZE];
        val = warpReduceSum(val);
        if (tid == 0) {
            *output = val;
        }
    }
}

__global__ void reduce_block(const int* input, int* output) {
    __shared__ int warpSums[WARPS_PER_BLOCK];
    int tid = threadIdx.x;
    int warpId = tid / WARP_SIZE;
    int laneId = tid % WARP_SIZE;

    int val = input[tid] + input[tid + BLOCK_SIZE];
    val = warpReduceSum(val);
    if (laneId == 0) {
        warpSums[warpId] = val;
    }
    __syncthreads();

    if (warpId == 0) {
        val = laneId < WARPS_PER_BLOCK ? warpSums[laneId] : 0;
        val = warpReduceSum(val);
        if (laneId == 0) {
            *output = val;
        }
    }
}

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    int input[2 * BLOCK_SIZE];
    int expected = 0;
    for (int i = 0; i < 2 * BLOCK_SIZE; ++i) {
        input[i] = i + 1;
        expected += input[i];
    }

    int results[4];
    int* dInput = nullptr;
    int* dOutput = nullptr;
    checkCuda(cudaMalloc(&dInput, sizeof(input)));
    checkCuda(cudaMalloc(&dOutput, sizeof(results)));
    checkCuda(cudaMemcpy(dInput, input, sizeof(input), cudaMemcpyHostToDevice));

    reduce_v1<<<1, BLOCK_SIZE>>>(dInput, dOutput);
    checkCuda(cudaGetLastError());
    reduce_v2<<<1, BLOCK_SIZE>>>(dInput, dOutput + 1);
    checkCuda(cudaGetLastError());
    reduce_v3<<<1, BLOCK_SIZE>>>(dInput, dOutput + 2);
    checkCuda(cudaGetLastError());
    reduce_block<<<1, BLOCK_SIZE>>>(dInput, dOutput + 3);
    checkCuda(cudaGetLastError());

    checkCuda(cudaMemcpy(results, dOutput, sizeof(results), cudaMemcpyDeviceToHost));
    bool passed = true;
    std::printf("CPU sum: %d\n", expected);
    for (int i = 0; i < 4; ++i) {
        bool matches = results[i] == expected;
        std::printf("V%d sum: %d  %s\n", i + 1, results[i], matches ? "PASS" : "FAIL");
        passed = passed && matches;
    }
    checkCuda(cudaFree(dInput));
    checkCuda(cudaFree(dOutput));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
