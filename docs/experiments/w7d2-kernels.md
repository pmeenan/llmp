<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave 7D-2 grouped NVFP4 and HC checks

Spark B, NVIDIA GB10, 48 SMs, CUDA driver API 13.0 and runtime 13.5,
2026-12-24. Built from `5cee284d5` with W7D-2 changes, preset `spark-local`.
The exclusive GPU job ran the following operator benchmark.

```sh
build/spark-local/benchmarks/llmp_decode_templates --case nvfp4_grouped_glu --rows 1024 --reps 5 --batches 3
```

The baseline runs separate grouped gate and up projections followed by GGML
SwiGLU on [hidden, used experts, tokens]. The fused kernel keeps both
projections until the epilogue. Inputs and outputs are F32 with NVFP4
weights. All 24 comparisons had zero relative RMS error. The clamped cases
use a limit of 7. Times are microseconds with the observed batch range.
Speedup divides the complete baseline time by fused time.

| Layout and routing | SwiGLU | Separate | Fused | Speedup |
| --- | --- | ---: | ---: | ---: |
| split K2048 N512, 8 of 256 experts | plain | 2950.55 (2888.58–2951.48) | 1374.19 (1367.75–1457.80) | 2.147× |
| split K2048 N512, 8 of 256 experts | clamped | 2946.18 (2813.94–2954.62) | 1390.53 (1371.33–1562.21) | 2.119× |
| split K2048 N512, 8 of 256 experts, skewed | plain | 2915.71 (2827.78–2916.76) | 1735.23 (1551.05–1737.77) | 1.680× |
| split K2048 N512, 8 of 256 experts, skewed | clamped | 2996.86 (2934.71–3000.46) | 1548.97 (1546.55–1631.55) | 1.935× |
| split K2048 N768, 8 of 128 experts | plain | 2454.11 (2453.52–2646.99) | 1784.00 (1777.40–1790.24) | 1.376× |
| split K2048 N768, 8 of 128 experts | clamped | 2566.27 (2450.95–2640.05) | 1782.92 (1776.09–1850.85) | 1.439× |
| split K2048 N768, 8 of 128 experts, skewed | plain | 2747.79 (2693.01–2756.77) | 2046.58 (2044.93–2134.13) | 1.343× |
| split K2048 N768, 8 of 128 experts, skewed | clamped | 2865.56 (2783.26–2872.65) | 2106.50 (2031.87–2141.86) | 1.360× |
| split K4096 N1536, 8 of 128 experts | plain | 9458.92 (9291.49–9461.95) | 7655.62 (7486.96–7675.37) | 1.236× |
| split K4096 N1536, 8 of 128 experts | clamped | 9445.44 (9278.78–9681.43) | 7518.69 (7509.01–7519.12) | 1.256× |
| split K4096 N1536, 8 of 128 experts, skewed | plain | 10144.15 (9864.14–10151.56) | 8393.65 (8316.57–8434.93) | 1.209× |
| split K4096 N1536, 8 of 128 experts, skewed | clamped | 10255.76 (9882.35–10426.52) | 8256.72 (8230.96–8434.58) | 1.242× |
| atoms K2048 N512, 8 of 256 experts | plain | 2763.14 (2634.23–2798.02) | 1513.15 (1463.92–1623.26) | 1.826× |
| atoms K2048 N512, 8 of 256 experts | clamped | 2786.94 (2653.23–2791.65) | 1593.90 (1437.74–1619.28) | 1.749× |
| atoms K2048 N512, 8 of 256 experts, skewed | plain | 2817.93 (2696.10–2846.62) | 1761.98 (1606.48–1768.69) | 1.599× |
| atoms K2048 N512, 8 of 256 experts, skewed | clamped | 2836.43 (2765.54–2888.74) | 1587.11 (1581.38–1609.82) | 1.787× |
| atoms K2048 N768, 8 of 128 experts | plain | 2334.69 (2328.87–2516.32) | 1997.85 (1847.97–2012.38) | 1.169× |
| atoms K2048 N768, 8 of 128 experts | clamped | 2333.70 (2330.61–2336.21) | 1831.57 (1829.48–1838.98) | 1.274× |
| atoms K2048 N768, 8 of 128 experts, skewed | plain | 2590.39 (2587.64–2754.72) | 2107.26 (2084.72–2245.37) | 1.229× |
| atoms K2048 N768, 8 of 128 experts, skewed | clamped | 2662.16 (2592.58–2697.52) | 2089.25 (2085.84–2250.16) | 1.274× |
| atoms K4096 N1536, 8 of 128 experts | plain | 8907.41 (8700.86–8907.81) | 7588.83 (7502.93–7754.75) | 1.174× |
| atoms K4096 N1536, 8 of 128 experts | clamped | 8725.22 (8708.30–8908.01) | 7546.90 (7398.69–7572.50) | 1.156× |
| atoms K4096 N1536, 8 of 128 experts, skewed | plain | 9738.90 (9585.27–9937.59) | 8531.88 (8348.79–8534.27) | 1.141× |
| atoms K4096 N1536, 8 of 128 experts, skewed | clamped | 9752.01 (9586.03–9950.84) | 8368.23 (8331.64–8491.33) | 1.165× |

The separate BF16 input/output checks are functional tests. These timings
cover synthetic operator inputs only. The hardware FP4 CUTLASS implementation
requires FP4 activation operands and its own stacked weight and scale layouts.
Quantizing the activation would change the arithmetic, so this comparison
excludes that implementation. No model-level throughput or qualification
claim follows from this benchmark.

For HC post-norm, `cuobjdump --dump-resource-usage` on the Spark build showed
64 registers per thread and zero stack and local bytes for the 1024-thread
20- and 32-column specializations. This verifies register allocation for
5120 × 4 and 8192 × 4, without measuring their end-to-end impact.
See also the [Sinkhorn storage checks](w7d2-sinkhorn-storage.md).

## Review measurements on Spark B

Same base, hardware and preset as above. Exclusive jobs used synthetic
operator inputs and CUDA events. Times below are median microseconds.

### Grouped NVFP4 SwiGLU

Job `w7dftime` used the grouped benchmark with uniform routing, K2048,
N512, 8 of 256 experts, 10 replays per batch, five alternating batches.
F32 separate includes the GGML SwiGLU as above. For BF16 input, the
separate time counts just the two projections to F32, omitting SwiGLU
and output conversion. The fused time includes both and writes BF16.
Even this lower bound for separate execution exceeds the fused time.
Plain and clamped F32 comparisons had zero relative RMS error.

| Layout | Rows | F32 separate | F32 fused | BF16 input projections | BF16 fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| split | 17 | 913.73 | 649.11 | 858.76 | 646.70 |
| split | 64 | 1925.88 | 1037.37 | 1938.68 | 990.34 |
| split | 256 | 2309.69 | 1192.89 | 2297.07 | 1104.31 |
| atoms | 17 | 817.91 | 612.49 | 893.77 | 611.37 |
| atoms | 64 | 1842.53 | 985.03 | 1824.77 | 1016.53 |
| atoms | 256 | 2194.76 | 1178.88 | 2148.20 | 1097.16 |

### Independent EXL3 inputs

Job `w7dftime` timed the selected decode test's eight heads, K256 N128,
F32 input, with CUDA graphs of 32 calls replayed ten times per sample,
five samples. Each cell gives the sum of eight independent call medians
followed by the median for one batched call (two four-head groups).
Three-, five- and six-head cases also passed the output and graph checks.

| Bits | 1 row | 2 rows | 4 rows |
| --- | ---: | ---: | ---: |
| 5 | 34.508 / 8.731 | 33.125 / 9.223 | 36.932 / 9.345 |
| 6 | 32.286 / 8.129 | 38.689 / 10.625 | 44.484 / 11.132 |
| 8 | 26.693 / 6.831 | 29.842 / 8.492 | 35.479 / 8.962 |

### Shifted Sinkhorn crossover

Jobs `w7dftime`, `w7dftime2` and `w7dftime3` timed the shifted GPU test
fixture at width 5120, four streams, F32 inputs and projection, 20 iterations.
Each arm used a CUDA graph, three warmups before each sample, 30 launches
per sample and three ABBA cycles. The decomposition normalizes the flattened
streams, runs the selected matrix product, computes both four-weight runs
(multiply, add, sigmoid and scale), runs Sinkhorn, folds the previous pre
weights and applies weighted RMS normalization. The other arm runs
`LaunchHcShiftSinkhorn` through the corridor. These are operator measurements
with reused buffers. No model throughput claim follows.

| Rows | Decomposed | Shifted | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 26.79 | 98.71 | 0.27× |
| 8 | 40.95 | 100.33 | 0.41× |
| 32 | 95.76 | 101.64 | 0.94× |
| 33 | 219.57 | 101.56 | 2.16× |
| 48 | 218.45 | 108.03 | 2.02× |
| 64 | 226.10 | 108.52 | 2.08× |
| 128 | 396.89 | 126.18 | 3.15× |
| 144 | 437.12 | 122.72 | 3.56× |
| 160 | 464.68 | 217.40 | 2.14× |
| 256 | 641.16 | 415.34 | 1.54× |
| 288 | 699.00 | 483.23 | 1.45× |
| 289 | 689.69 | 682.10 | 1.01× |
| 290 | 692.93 | 701.76 | 0.99× |
| 433 | 903.03 | 908.85 | 0.99× |
| 512 | 1063.91 | 942.74 | 1.13× |
| 896 | 1724.09 | 1811.33 | 0.95× |
| 1024 | 2004.92 | 1811.57 | 1.11× |
| 2048 | 3856.81 | 4059.40 | 0.95× |
| 4096 | 7431.41 | 7898.53 | 0.94× |

Dispatch admits **33 through 288 rows** for the shifted form. At 289
the fastest decomposition (662.11 µs) beat the slowest fused sample
(687.27 µs) and the median gain fell below 5%. The next row regressed.
Larger sizes alternate between wins and losses as additional blocks run,
so the isolated wins at 512 and 1024 do not extend the range. The
unshifted corridor keeps its own schedule.
