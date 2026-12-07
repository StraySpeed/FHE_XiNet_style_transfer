# CPU CKKS inference: naive and optimized

Two C++ executables evaluate the same folded c64 student at **128 × 128**, with three residual blocks and six quadratic activations. The reported checkpoint is the Spaghetti HerPN 3,000-step student with BN statistics frozen after step 1,000. No weights are embedded in the binaries.

| Executable | Implementation | Difference |
|---|---|---|
| `xinet_ckks_naive` | [naive.cpp](naive.cpp), [encrypted.h](encrypted.h) | Standard OpenFHE encoding and separate multiply/add |
| `xinet_ckks` | [main.cpp](main.cpp), [optimized.h](optimized.h) | Custom public-weight encoding and fused multiply-add |

Both share [model.h](model.h) for the graph, [packing.h](packing.h) for SIMD layout and diagonal programs, and [io.h](io.h) for binary I/O and metrics. **Naive already includes BSGS, rotation hoisting/reuse, delayed rescaling, and both folding transformations.** To disable these independently, use the separate [ablation implementation](../ablation/README.md).

## Optimizations

### Packing and BSGS

Polyphase SIMD packing maps convolution, average pooling, and nearest upsampling into sparse diagonal linear operators. Baby-step/giant-step (BSGS) decomposes each rotation into a reusable baby step and a giant step. The evaluator caches needed baby rotations per input ciphertext, reuses OpenFHE rotation precomputation, accumulates adjusted plaintext diagonals within each giant-step group, and rotates the group result.

![Direct diagonal evaluation versus baby-step/giant-step evaluation](../figures/figure_54x-8.png)

The diagram uses a small illustrative group; the implementation uses **base 128**. BSGS reduces the recorded full-graph rotation count, but is not automatically faster for every layer: the ablation study found an unfavorable tradeoff for the first convolution.

### Delayed rescaling

Products with matching levels and scales are accumulated before rescaling. Each BSGS group is rescaled once, followed by its giant rotation and accumulation into the output. This replaces a rescale after every ciphertext–plaintext product.

![Rescaling every product versus rescaling an accumulated group](../figures/figure_64x-8.png)

This reduces the number of rescale calls, not the linear layer's multiplicative depth. A linear operator still advances one level. The selected full graph uses 740 explicit rescale calls; the ablation with delayed linear rescaling disabled uses 15,256.

### HerPN folding

The student's trained HerPN uses the Hermite bases `1`, `x`, and `(x^2 - 1) / sqrt(2)`. Frozen basis-wise BN, basis weights, and channelwise affine parameters are combined into three public coefficients per channel. CKKS evaluates the result as `(a*x + b)*x + c`.

![Frozen HerPN converted into a quadratic evaluated in Horner form](../figures/figure_74x-8.png)

This is algebraic folding of an already trained quadratic function, not a fresh ReLU approximation. It is also distinct from ordinary Conv–BN folding: normalization is inside the activation's polynomial basis, so it becomes polynomial coefficients. The implemented Horner schedule consumes two levels per activation: one ciphertext–plaintext multiplication and one ciphertext–ciphertext multiplication, each followed by rescaling.

### Residual gain folding

For `y = x + g * Conv2(P(Conv1(x)))`, export replaces the second convolution's parameters with `W' = g*W` and `b' = g*b`, and sets `g = 1`. The training gain is 0.1. This removes a separate encrypted scaling operation from each residual block without changing the plaintext function apart from rounding.

![Residual gain absorbed into the second convolution's weights and bias](../figures/figure_84x-8.png)

Both folding transformations are performed by [folding.py](../src/fhe_xinet/folding.py) when producing `final.pt`. They are separate switches in the ablation evaluator.

### Additional optimized CPU primitives

[optimized.h](optimized.h) adds two optimizations on top of the shared graph and schedule:

- **Public-weight encoder:** caches per-level parameter objects and parallelizes RNS lifting and NTT conversion across limbs. It retains OpenFHE's FFT and quantization conventions for bounded, real, full-slot, scale-degree-one values. It is restricted to native 64-bit OpenFHE 1.5.0 and checks its supported range.
- **Fused multiply-add:** accumulates aligned ciphertext–plaintext products directly into output RNS coefficients, avoiding temporary product ciphertexts and repeated copying. The first product uses OpenFHE to establish metadata; later terms check matching levels, scales, and shapes.

RNS and NTT are underlying OpenFHE mechanisms. The custom path reuses those mechanisms; it does not introduce a new encryption scheme or change weight precision. The `fused` diagnostic mode enables only fused multiply-add while retaining standard encoding.

## Build

Use Linux/WSL with a C++17 compiler, CMake ≥ 3.16, OpenMP, and **OpenFHE 1.5.0 exactly**, built with `NATIVE_SIZE=64`, `MATHBACKEND=4`, and OpenMP enabled. The custom encoder depends on this version and representation. From the repository root:

```bash
cmake -S ckks -B ckks/build -DCMAKE_BUILD_TYPE=Release
cmake --build ckks/build -j 2
export OMP_NUM_THREADS=2
```

If OpenFHE is outside CMake's search path, add `-DOpenFHE_DIR=/path/to/install/lib/OpenFHE` to configuration. The executables use two CPU threads and check the OpenFHE thread setting; set `OMP_NUM_THREADS=2` before every invocation. They do not use a GPU.

## Prepare and validate a payload

Install the Python project and train or obtain a compatible folded `final.pt` as described in the [main README](../README.md). From the repository root:

```bash
python scripts/export_ckks.py --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt --images assets/astronaut.png --output artifacts/ckks_payload
ckks/build/xinet_ckks_naive plan artifacts/ckks_payload/weights.bin artifacts/ckks_plan
ckks/build/xinet_ckks_naive plain artifacts/ckks_payload/weights.bin artifacts/ckks_plain artifacts/ckks_payload/astronaut.bin
ckks/build/xinet_ckks_naive verify artifacts/ckks_payload/weights.bin artifacts/ckks_packing artifacts/ckks_payload/astronaut.bin
ckks/build/xinet_ckks micro artifacts/ckks_payload/weights.bin artifacts/ckks_micro
```

Every output directory must be new. Export accepts multiple images with unique filename stems. `weights.bin` stores ordinary FP64 tensors; it is not a cache of encoded CKKS plaintexts.

| Command | What it checks |
|---|---|
| `plan` | Cryptographic parameters, rotation keys, and linear-operator structure; no key generation |
| `plain` | Direct C++ FP64 inference against the exported PyTorch FP64 reference |
| `verify` | All 28 packed graph stages against direct arithmetic |
| `micro` | Representative weight encodings and fused products against standard OpenFHE RNS coefficients |

The preserved microbenchmark verified 418 weight-encoding cases and four fused multiply-add cases exactly at the RNS coefficient level. These checks complement full encrypted inference; they do not establish bitwise-identical outputs from independently keyed CKKS runs.

## Run encrypted inference

```bash
ckks/build/xinet_ckks_naive encrypted artifacts/ckks_payload/weights.bin artifacts/ckks_naive_run artifacts/ckks_payload/astronaut.bin
ckks/build/xinet_ckks encrypted artifacts/ckks_payload/weights.bin artifacts/ckks_optimized_run artifacts/ckks_payload/astronaut.bin
```

Multiple sample `.bin` paths may follow the output directory. To reproduce the recorded input selection, export `assets/celeba_2400/val/166936.jpg` and `168943.jpg` instead of the example image, and pass both generated sample payloads. To use the preserved measured model, substitute `models/aespa_freeze1000_v1/spaghetti/herpn_frozen/final.pt` for the newly trained checkpoint.

The naive executable also accepts `--stop=N` for graph-prefix diagnostics. Prefix runs are not full inference. The optimized executable supports `micro`, `encrypted`, and `fused`; the planning/plaintext commands belong to `xinet_ckks_naive`.

## Fixed cryptographic graph

| Setting | Value |
|---|---|
| Scheme / security target | RNS-CKKS / `HEStd_128_classic` |
| Ring dimension / slots | 65,536 / 32,768 |
| Multiplicative-depth budget | 30 |
| Scale / first modulus | 40 / 60 bits |
| Key switching | HYBRID, three large digits |
| Scaling / secret distribution | FLEXIBLEAUTO / UNIFORM_TERNARY |
| Final level / scale degree | 29 / 1 |
| Output ciphertexts | 2 |
| Recorded rotations / CT×PT / CT×CT | 946 / 15,240 / 16 |
| Recorded plaintext encodings / rescales | 15,307 / 740 |

The level schedule is 17 linear operators × 1 plus six activations × 2. No bootstrapping or intermediate decryption is used. Changing image size, channel widths, activation count, or encryption parameters requires updating and revalidating the graph and packing.

The local executable performs client key generation, encryption, and final decryption in one process. The server evaluator receives the model and evaluation context, not the secret key. Weights remain plaintext.

## Recorded CPU comparison

Student model, two 128 × 128 CelebA faces (`166936`, `168943`), i7-12700F, two threads, OpenFHE 1.5.0. Server times are means across the two inputs; RSS and errors are maxima. Errors are against raw PyTorch FP32 outputs in pixel units.

| Path | Server time, including streamed encoding | Peak RSS | Max absolute error | Max per-image RMSE |
|---|---:|---:|---:|---:|
| Naive | 565.905 s | 6.333 GiB | 0.005284 | 0.000255 |
| Optimized encoder + fused multiply-add | 334.674 s | 6.333 GiB | 0.011677 | 0.000276 |

This is a **1.69× speedup** with the same graph, packing, operation counts, and cryptographic settings. The preserved comparison reused historical naive measurements and ran sequentially with independent keys. Source records are locally preserved in `artifacts/ckks_opt_v1/report/summary.json`, outside Git. The [ablation README](../ablation/README.md) reports the independent optimization switches; its standard encoder and different timing protocol produce different absolute times.

## Output and timing semantics

- `setup.json`: context/key setup times and setup memory.
- `<sample>/layers.jsonl`: stage times, levels, scale degree, ciphertext count, and RSS.
- `<sample>/metrics.json`: server/client times, operation counts, FP32/FP64 errors, and peak RSS; the optimized path also records linear-stage timing categories.
- `<sample>/decrypted.f64`: little-endian float64, shape `(3,128,128)`, raw normalized BGR.

`server_seconds` includes streamed weight encoding inside inference. It excludes context/key setup and client encryption/decryption, and is not an offline-encoding-excluded online measurement. Public weight diagonals are prepared as needed; no complete encoded-weight cache is retained. RSS includes keys and is a cumulative process high-water mark across multiple inputs. Errors are computed before display clipping.

For a comparison that separates public preparation from online segments, use the CPU adapter and GPU path in [ckks_fides/](../ckks_fides/README.md).
