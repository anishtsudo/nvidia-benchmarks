#!/usr/bin/env python3
"""Verify the Metal GEMM kernels, or benchmark them and save raw samples and a CSV."""
import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / 'build/03_metal_gemm'
KERNELS = ['naive', 'tiled16', 'tiled32', 'register4', 'mps_fp32']
CHECKS = [(1, 1, 1), (17, 31, 23), (63, 65, 37), (128, 128, 128), (256, 256, 256)]
SIZES = [(128, 128, 128), (256, 256, 256), (512, 512, 512), (1024, 1024, 1024), (127, 255, 63)]
INVALID = [['0', '1', '1'], ['-1', '3', '4'], ['1', '1', '1', '0'], ['bad', '2', '3']]


def run(dims, iterations, warmup):
    result = subprocess.run([str(BINARY), *map(str, dims), str(iterations), str(warmup)],
                            text=True, capture_output=True, timeout=300)
    if result.returncode:
        raise SystemExit(result.stderr)
    case = json.loads(result.stdout)
    assert [row['kernel'] for row in case['results']] == KERNELS
    assert all(row['valid'] and row['max_scaled_error'] <= 1 for row in case['results'])
    assert case['cpu_max_scaled_error'] <= 1
    return case


def verify():
    for dims in CHECKS:
        run(dims, 3, 1)
        print(f'PASS: {dims}, all five implementations')
    for arguments in INVALID:
        assert subprocess.run([str(BINARY), *arguments], capture_output=True).returncode != 0
    print('PASS: invalid dimensions and iteration counts rejected')


def benchmark(out, iterations, warmup):
    data = {'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
            'source_sha256': hashlib.sha256((ROOT / 'src/03_metal_gemm.mm').read_bytes()).hexdigest(),
            'timing_scope': 'Metal command buffer GPU time; allocation and CPU validation excluded',
            'cases': [run(dims, iterations, warmup) for dims in SIZES]}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(data, indent=2) + '\n')
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['shape', 'kernel', 'p50_ms', 'gflops', 'speedup_vs_naive', 'max_scaled_error'])
        for case in data['cases']:
            baseline = case['results'][0]['p50_ms']
            for row in case['results']:
                size = f"{case['M']}x{case['N']}x{case['K']}"
                speedup = baseline / row['p50_ms']
                writer.writerow([size, row['kernel'], row['p50_ms'], row['gflops'], speedup, row['max_scaled_error']])
                print(f"{size:>14} {row['kernel']:>10}: {row['gflops']:8.1f} GFLOP/s, {speedup:5.2f}x naive")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Benchmark and write results here; omit to only verify')
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()
    if not BINARY.is_file():
        parser.error('Build first: make metal')
    if args.out:
        benchmark(args.out, args.iterations, args.warmup)
    else:
        verify()
