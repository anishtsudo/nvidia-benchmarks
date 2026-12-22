# Metal kernels on the Apple M4

`src/03_metal_gemm.mm` ports the naive, tiled16, tiled32 and register4 kernels to Metal and compares them with Metal Performance Shaders (MPS). Inputs, tile shapes and error tolerance match the CUDA version.

Median FP32 throughput at 1024³ on a 10-core M4 GPU, 20 samples per kernel:

| Kernel | GFLOP/s | Speedup over naive |
| --- | ---: | ---: |
| naive | 348 | 1.00× |
| tiled16 | 619 | 1.78× |
| tiled32 | 632 | 1.82× |
| register4 | 1221 | 3.51× |
| MPS | 3359 | 9.66× |

As on the RTX A5000, register tiling is the fastest handwritten kernel at 1024³ and loses to tiled16 at 128³. See [all shapes](summary.csv) and [raw samples](results.json).

## Method and limits

- Times are GPU execution times from the Metal command buffer. Allocation and CPU checks are excluded.
- Each kernel is warmed up for at least 300 ms. Without that, the first kernel ran before the GPU clock had risen and looked up to three times slower at 128³.
- MPS is checked against a double-precision CPU sum, then each kernel's full output is checked against MPS.
- This is the last of three runs on battery power. At 1024³, register4 ranged from 1221 to 1330 GFLOP/s across them. In one run, four of the five kernels at 127×255×63 measured about a quarter of their usual throughput.
- Metal and CUDA timers differ, so compare speedups within one GPU, not raw numbers between them.

## Reproduce

```sh
make metal
python3 scripts/metal_benchmark.py
python3 scripts/metal_benchmark.py --out results/my-run
```
