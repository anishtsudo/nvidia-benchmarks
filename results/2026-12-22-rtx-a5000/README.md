# Four-by-four register tiling on the RTX A5000

At 1024³, each of the 256 blocks computes a 64×64 output tile. Each thread reuses four A and four B values for 16 multiply-adds per inner iteration. Five warmups and twenty CUDA-event samples gave 8.10 TFLOP/s for this kernel, 2.20 for shared tiled16, 1.70 for naive and 14.07 for strict FP32 cuBLAS. See [all shapes](summary.csv) and [samples and correctness](results.json).

The larger tile has a cost. At 128³ there are only four register-tiled blocks. Median throughput fell to 315 GFLOP/s compared with 514 for tiled16. Limited available parallel work is a plausible reason. The experiment does not isolate occupancy or cache effects.

An independent Nsight Systems 2024.6.2 CUDA trace at 1024³ gave a median of 263,425 ns for register4 and 975,828 ns for tiled16. [Kernel summary](kernel-timeline.csv) includes correctness and warmup launches. NVIDIA hardware counters were unavailable. No claim about achieved occupancy or measured memory traffic is made.

Reproduce from the repository root with an appropriate device mask. Use a fresh output directory.

```sh
make build/02_gemm_comparison ARCH=sm_86
./scripts/verify.sh
python3 scripts/benchmark.py --out build/experiment
nsys profile --sample=none --cpuctxsw=none --trace=cuda --output=build/timeline ./build/02_gemm_comparison 1024 1024 1024 20 5
nsys stats --report cuda_gpu_kern_sum --format csv build/timeline.nsys-rep
```
