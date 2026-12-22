// Row-major FP32 GEMM on Apple GPUs: naive -> threadgroup tiling -> register tiling -> MPS.
// Metal counterpart of 02_gemm_comparison.cu: same inputs, tolerance and tile shapes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static const char* shader = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Shape { uint m, n, k; };

kernel void naive(constant Shape& d [[buffer(0)]], device const float* a [[buffer(1)]],
                  device const float* b [[buffer(2)]], device float* c [[buffer(3)]],
                  uint2 id [[thread_position_in_grid]]) {
    uint row = id.y, col = id.x;
    if (row >= d.m || col >= d.n) return;
    float sum = 0;
    for (uint inner = 0; inner < d.k; ++inner)
        sum = fma(a[row * d.k + inner], b[inner * d.n + col], sum);
    c[row * d.n + col] = sum;
}

template<uint Tile>
kernel void tiled(constant Shape& d [[buffer(0)]], device const float* a [[buffer(1)]],
                  device const float* b [[buffer(2)]], device float* c [[buffer(3)]],
                  threadgroup float* as [[threadgroup(0)]], threadgroup float* bs [[threadgroup(1)]],
                  uint2 id [[thread_position_in_grid]], uint2 t [[thread_position_in_threadgroup]]) {
    uint row = id.y, col = id.x;
    float sum = 0;
    for (uint base = 0; base < d.k; base += Tile) {
        uint ak = base + t.x, bk = base + t.y;
        as[t.y * Tile + t.x] = row < d.m && ak < d.k ? a[row * d.k + ak] : 0;
        bs[t.y * Tile + t.x] = bk < d.k && col < d.n ? b[bk * d.n + col] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint inner = 0; inner < Tile; ++inner)
            sum = fma(as[t.y * Tile + inner], bs[inner * Tile + t.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < d.m && col < d.n) c[row * d.n + col] = sum;
}
template [[host_name("tiled16")]] kernel void tiled<16>(constant Shape&, device const float*,
    device const float*, device float*, threadgroup float*, threadgroup float*, uint2, uint2);
template [[host_name("tiled32")]] kernel void tiled<32>(constant Shape&, device const float*,
    device const float*, device float*, threadgroup float*, threadgroup float*, uint2, uint2);

// A 16 x 16 threadgroup covers a 64 x 64 output region; each thread owns 4 x 4 outputs.
kernel void register4(constant Shape& d [[buffer(0)]], device const float* a [[buffer(1)]],
                      device const float* b [[buffer(2)]], device float* c [[buffer(3)]],
                      threadgroup float* left [[threadgroup(0)]], threadgroup float* right [[threadgroup(1)]],
                      uint2 group [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]]) {
    uint row = group.y * 64 + t.y, col = group.x * 64 + t.x;
    float4 sums[4] = {float4(0), float4(0), float4(0), float4(0)};
    for (uint base = 0; base < d.k; base += 16) {
        for (uint i = 0; i < 4; ++i) {
            uint r = row + i * 16, s = col + i * 16;
            left[(t.y + i * 16) * 16 + t.x] = r < d.m && base + t.x < d.k ? a[r * d.k + base + t.x] : 0;
            right[t.y * 64 + t.x + i * 16] = base + t.y < d.k && s < d.n ? b[(base + t.y) * d.n + s] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < 16; ++q) {
            float4 r = float4(right[q * 64 + t.x], right[q * 64 + t.x + 16],
                              right[q * 64 + t.x + 32], right[q * 64 + t.x + 48]);
            for (uint i = 0; i < 4; ++i)
                sums[i] = fma(float4(left[(t.y + i * 16) * 16 + q]), r, sums[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            if (row + i * 16 < d.m && col + j * 16 < d.n)
                c[(row + i * 16) * d.n + col + j * 16] = sums[i][j];
}
)METAL";

static void fill(float* values, size_t count, uint32_t& state) {
    for (size_t i = 0; i < count; ++i) {
        state = 1664525u * state + 1013904223u;
        values[i] = float(state >> 8) / float(1u << 24) - 0.5f;
    }
}

static double scaled_error(float actual, double expected) {
    if (!std::isfinite(actual)) return INFINITY;
    return std::abs(double(actual) - expected) / (1e-4 + 1e-4 * std::abs(expected));
}

static int number(const char* text, int limit) {
    std::string value(text);
    size_t used = 0;
    int result = std::stoi(value, &used);
    if (used != value.size() || result <= 0 || result > limit)
        throw std::runtime_error("Arguments must be positive integers within supported limits");
    return result;
}

static std::runtime_error failure(const std::string& what, NSError* error) {
    return std::runtime_error(what + ": " + (error ? error.localizedDescription.UTF8String : "unknown error"));
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc < 4 || argc > 6)
                throw std::runtime_error("Usage: 03_metal_gemm M N K [iterations=20] [warmup=5]; dimensions <= 8192");
            int m = number(argv[1], 8192), n = number(argv[2], 8192), k = number(argv[3], 8192);
            int iterations = argc > 4 ? number(argv[4], 10000) : 20;
            int warmup = argc > 5 ? number(argv[5], 1000) : 5;

            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device) throw std::runtime_error("No Metal device available");
            id<MTLCommandQueue> queue = [device newCommandQueue];
            NSError* error = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:@(shader) options:nil error:&error];
            if (!library) throw failure("Shader compilation failed", error);

            size_t outputs = size_t(m) * n;
            auto buffer = [&](size_t count) {
                id<MTLBuffer> result = [device newBufferWithLength:count * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
                if (!result) throw std::runtime_error("Buffer allocation failed");
                return result;
            };
            id<MTLBuffer> a = buffer(size_t(m) * k), b = buffer(size_t(k) * n), c = buffer(outputs);
            const float* av = static_cast<const float*>(a.contents);
            const float* bv = static_cast<const float*>(b.contents);
            const float* cv = static_cast<const float*>(c.contents);
            uint32_t seed = 42;
            fill(static_cast<float*>(a.contents), size_t(m) * k, seed);
            fill(static_cast<float*>(b.contents), size_t(k) * n, seed);

            using Encode = std::function<void(id<MTLCommandBuffer>)>;
            // Returns GPU execution time in milliseconds.
            auto run = [&](const Encode& encode) {
                @autoreleasepool {
                    id<MTLCommandBuffer> commands = [queue commandBuffer];
                    encode(commands);
                    [commands commit];
                    [commands waitUntilCompleted];
                    if (commands.status != MTLCommandBufferStatusCompleted)
                        throw failure("GPU execution failed", commands.error);
                    return (commands.GPUEndTime - commands.GPUStartTime) * 1e3;
                }
            };

            struct { uint32_t m, n, k; } shape = {uint32_t(m), uint32_t(n), uint32_t(k)};
            // side: threadgroup width/height. region: output width/height it covers. shared: floats per tile buffer.
            auto kernel = [&](const char* name, NSUInteger side, NSUInteger region, NSUInteger shared) -> Encode {
                NSError* problem = nil;
                id<MTLFunction> function = [library newFunctionWithName:@(name)];
                id<MTLComputePipelineState> pipeline =
                    function ? [device newComputePipelineStateWithFunction:function error:&problem] : nil;
                if (!pipeline) throw failure(std::string(name) + " pipeline failed", problem);
                if (pipeline.maxTotalThreadsPerThreadgroup < side * side)
                    throw std::runtime_error(std::string(name) + " needs a larger threadgroup than this GPU allows");
                return [=](id<MTLCommandBuffer> commands) {
                    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                    [encoder setComputePipelineState:pipeline];
                    [encoder setBytes:&shape length:sizeof(shape) atIndex:0];
                    [encoder setBuffer:a offset:0 atIndex:1];
                    [encoder setBuffer:b offset:0 atIndex:2];
                    [encoder setBuffer:c offset:0 atIndex:3];
                    if (shared) {
                        [encoder setThreadgroupMemoryLength:shared * sizeof(float) atIndex:0];
                        [encoder setThreadgroupMemoryLength:shared * sizeof(float) atIndex:1];
                    }
                    [encoder dispatchThreadgroups:MTLSizeMake((n + region - 1) / region, (m + region - 1) / region, 1)
                            threadsPerThreadgroup:MTLSizeMake(side, side, 1)];
                    [encoder endEncoding];
                };
            };

            auto matrix = [&](id<MTLBuffer> data, int rows, int columns) {
                MPSMatrixDescriptor* layout = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns
                    rowBytes:columns * sizeof(float) dataType:MPSDataTypeFloat32];
                return [[MPSMatrix alloc] initWithBuffer:data descriptor:layout];
            };
            MPSMatrix *ma = matrix(a, m, k), *mb = matrix(b, k, n), *mc = matrix(c, m, n);
            MPSMatrixMultiplication* multiply = [[MPSMatrixMultiplication alloc] initWithDevice:device
                resultRows:m resultColumns:n interiorColumns:k];
            Encode mps = [=](id<MTLCommandBuffer> commands) {
                [multiply encodeToCommandBuffer:commands leftMatrix:ma rightMatrix:mb resultMatrix:mc];
            };

            std::vector<std::pair<std::string, Encode>> kernels = {
                {"naive", kernel("naive", 16, 16, 0)},
                {"tiled16", kernel("tiled16", 16, 16, 256)},
                {"tiled32", kernel("tiled32", 32, 32, 1024)},
                {"register4", kernel("register4", 16, 64, 1024)},
                {"mps_fp32", mps},
            };

            // Check MPS against an independent double-precision CPU sum, then every kernel against MPS.
            std::memset(c.contents, 0xff, outputs * sizeof(float));
            run(mps);
            std::vector<float> reference(cv, cv + outputs);
            size_t samples = outputs <= 65536 && k <= 256 ? outputs : std::min<size_t>(128, outputs);
            double cpu_max_error = 0;
            for (size_t sample = 0; sample < samples; ++sample) {
                size_t index = samples == outputs ? sample : sample * (outputs - 1) / (samples - 1);
                size_t row = index / n, col = index % n;
                double sum = 0;
                for (int inner = 0; inner < k; ++inner)
                    sum += double(av[row * k + inner]) * bv[size_t(inner) * n + col];
                cpu_max_error = std::max(cpu_max_error, scaled_error(reference[index], sum));
            }
            if (cpu_max_error > 1) throw std::runtime_error("MPS failed the independent double-precision CPU reference");

            std::cout << std::setprecision(9) << "{\"M\":" << m << ",\"N\":" << n << ",\"K\":" << k
                      << ",\"gpu\":\"" << device.name.UTF8String << "\",\"os\":\""
                      << NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String
                      << "\",\"seed\":42,\"warmup\":" << warmup << ",\"iterations\":" << iterations
                      << ",\"rtol\":0.0001,\"atol\":0.0001,\"cpu_reference_samples\":" << samples
                      << ",\"cpu_max_scaled_error\":" << cpu_max_error << ",\"results\":[";
            bool first = true;
            for (const auto& entry : kernels) {
                std::memset(c.contents, 0xff, outputs * sizeof(float)); // NaN sentinel
                run(entry.second);
                double max_absolute = 0, max_scaled = 0;
                for (size_t i = 0; i < outputs; ++i) {
                    max_scaled = std::max(max_scaled, scaled_error(cv[i], reference[i]));
                    max_absolute = std::max(max_absolute, std::abs(double(cv[i]) - reference[i]));
                }
                if (max_scaled > 1) throw std::runtime_error(entry.first + " failed full-output correctness check");
                // Keep the GPU busy for 300 ms too: from idle, its clock is still rising and early kernels look slow.
                NSDate* begin = [NSDate date];
                for (int i = 0; i < warmup || -begin.timeIntervalSinceNow < 0.3; ++i) run(entry.second);
                std::vector<double> latency;
                for (int i = 0; i < iterations; ++i) {
                    double ms = run(entry.second);
                    if (!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("Invalid timing measurement");
                    latency.push_back(ms);
                }
                std::vector<double> sorted = latency;
                std::sort(sorted.begin(), sorted.end());
                double p50 = sorted[sorted.size() / 2];
                std::cout << (first ? "" : ",") << "{\"kernel\":\"" << entry.first
                          << "\",\"valid\":true,\"max_abs_error\":" << max_absolute
                          << ",\"max_scaled_error\":" << max_scaled << ",\"p50_ms\":" << p50
                          << ",\"gflops\":" << (2.0 * m * n * k / (p50 * 1e6)) << ",\"latencies_ms\":[";
                for (size_t i = 0; i < latency.size(); ++i) std::cout << (i ? "," : "") << latency[i];
                std::cout << "]}";
                first = false;
            }
            std::cout << "]}\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "Metal GEMM: " << error.what() << '\n';
            return 1;
        }
    }
}
