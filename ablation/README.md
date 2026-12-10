# CKKS optimization ablation

An independent **CPU-only** experiment path for the Spaghetti c64 HerPN **3,000-step student**, with BN statistics frozen after step 1,000 and 128 × 128 inputs. It reuses graph/packing/I/O definitions from `ckks/` and builds a separate `xinet_ablation` executable. It does not modify the student, checkpoints, or production CPU/GPU evaluators.

The study separates BSGS, delayed rescaling, **HerPN folding**, and **residual gain folding**. RNS, NTT, packing, rotation hoisting, the standard OpenFHE encoder, and ordinary multiply/add remain common to all arms. The custom encoder and fused multiply-add in `ckks/optimized.h` are not enabled here.

## Experimental factors

### Three-factor comparison (BSGS / combined folding / delayed rescaling)

The presentation-oriented design in [three_factor.json](configs/three_factor.json) ties both folds together: **F=0 means H=G=0; F=1 means H=G=1**. The existing four-factor design and all preserved results remain available. The backend retains its B/D/H/G IDs; reports display the simpler B/F/D IDs for this design.

| Display arm | BSGS | Both folds | Delay | Backend arm |
|---|---:|---:|---:|---|
| B0F0D0 | 0 | 0 | 0 | B0D0H0G0 |
| B0F0D1 | 0 | 0 | 1 | B0D1H0G0 |
| B0F1D0 | 0 | 1 | 0 | B0D0H1G1 |
| B0F1D1 | 0 | 1 | 1 | B0D1H1G1 |
| B1F0D0 | 1 | 0 | 0 | B1D0H0G0 |
| B1F0D1 | 1 | 0 | 1 | B1D1H0G0 |
| B1F1D0 | 1 | 1 | 0 | B1D0H1G1 |
| B1F1D1 | 1 | 1 | 1 | B1D1H1G1 |

```bash
python ablation/run.py plan --config ablation/configs/three_factor.json --payload artifacts/ablation_example/payload --output artifacts/ablation_example/three_factor_plans
python ablation/run.py benchmark --config ablation/configs/three_factor.json --payload artifacts/ablation_example/payload --output artifacts/ablation_example/three_factor_runs
```

This is a fixed-context comparison: depth budget 51, because F=0 consumes 50 levels and F=1 consumes 29. On the local configuration OpenFHE chooses N=131,072; conservative key-memory estimates are **171.39 GiB without BSGS and 16.76 GiB with BSGS**. The 2026-12-09 check skipped all 48 planned full-model runs (8 arms × 2 inputs × 3 repeats) before key generation at the 12 GiB gate. These are **unmeasured arms**, not zero-second results or observed OOMs. Even the first residual block at fixed depth 10 estimates 19.78 GiB of keys without BSGS. Do not silently bypass this limitation by presenting layer results as full-model results.

A separate deployment-parameter comparison could use depth budgets 51 for F=0 and 30 for F=1. It would also change Q and the security-selected ring dimension, so label it separately from the fixed-context factorial. F=1 can leave more remaining limbs in the fixed-depth-51 experiment; folding is not guaranteed to reduce wall time unless its depth savings are reflected in the chosen parameters.

### Client cost and communication audit

The same build produces a separate `xinet_client_cost` executable. It does not change the CPU/GPU inference paths or store a full encoded-weight cache.

```bash
python ablation/run.py build
python ablation/run.py client --payload artifacts/ablation_example/payload --output artifacts/ablation_example/client --repeats 20

# Python display path on previously saved, raw normalized BGR outputs
python ablation/postprocess.py --inputs artifacts/ckks_optimized_run/166936/decrypted.f64 artifacts/ckks_optimized_run/168943/decrypted.f64 --output artifacts/ablation_example/python_postprocess.json
```

`client` writes a protocol, per-image measurements, `summary.json`, and `REPORT.md`. It measures actual input encode/encrypt, binary ciphertext serialization/deserialization, and local decode/decrypt. **The output is a level-29 ciphertext of the preserved plaintext reference**, with the same shape/components/scale as the deployed result; the probe does not execute the encrypted model. Full-inference decryption times already exist in the production `metrics.json` files and should be reported alongside this controlled probe. Its output error is a fresh-encryption round-trip error, not accumulated model inference error.

The OpenFHE binary serializer sends key bytes to a counting stream: no multi-GB key files, no secret-key file, and no network upload. For ciphertexts, a real in-memory round trip verifies byte counts and preserves input RNS coefficients exactly. Keys are counted once; the key counting timer is not a serialization-throughput benchmark. Report context, rotation keys, and relinearization keys as initial session upload; public-key upload is optional for this evaluator; the secret key remains client-only. TLS/TCP framing, network RTT and congestion are excluded.

On the preserved Spaghetti 3k parameters (N=65,536, 32,768 slots, depth 30, 43 rotation keys), the 2026-12-09 probe measured:

| Payload | Binary bytes | Interpretation |
|---|---:|---|
| Input ciphertext vector, 2 ciphertexts | 65,018,237 | Per image upload; about 62 MiB |
| Output ciphertext vector, 2 ciphertexts at level 29 | 4,197,481 | Per image download; about 4 MiB; level-matched probe |
| Context | 2,109 | Per session |
| Relinearization key archive | 122,695,729 | Per key lifetime |
| Rotation key archive (43 keys) | 5,275,730,757 | Per key lifetime |
| Public key | 32,510,131 | Optional upload |
| Secret key | 16,256,152 | Client-only storage, never uploaded |

Initial context + evaluation keys total **5,398,428,595 bytes (5.03 GiB)**. Reusing the same session keys reduces steady per-image transfer to **69,215,718 bytes (66.01 MiB)**. At a sustained symmetric 100 Mbps, the bandwidth-only lower bounds are 5.54 seconds per image and 431.87 seconds for initial key/context upload; these are calculations, not network measurements.

Two inputs × 20 measured iterations, after two warmups per input: median encode/encrypt was 306.88 / 326.32 ms; level-matched decode/decrypt/unpack was 36.63 / 39.25 ms. The preserved actual full-inference CPU logs give mean encryption 342.67 ms and decryption 41.40 ms over the same two images (one historical run per image). These sets are not a new paired backend comparison.

The selected student has **no final sigmoid**. Its display path is `(y+1)*127.5`, clipping, rounding and BGR-to-RGB conversion. CPU PyTorch FP32 timing on the actual preserved decrypted outputs was 0.136 / 0.163 ms per image; PNG compression to memory was 4.21 / 3.49 ms. An isolated hypothetical sigmoid display path took 0.143 / 0.231 ms, but applying it to this model would change its output incorrectly. These desktop results do not benchmark a phone. Local measurement files are in `artifacts/ablation_20261209_v2/`, outside Git.

Arm IDs encode four binary switches, from `B0D0H0G0` to `B1D1H1G1`:

| Factor | 0: disabled | 1: enabled |
|---|---|---|
| B: BSGS | Direct rotation for each diagonal, with reuse | Base-128 baby-step/giant-step grouping |
| D: delayed rescaling | Rescale each linear CT×PT product before accumulation | Accumulate compatible products, then rescale each group |
| H: HerPN folding | Evaluate frozen Hermite bases, BN, basis weights, and affine parameters explicitly | Channelwise Horner polynomial `(a*x+b)*x+c` |
| G: residual gain folding | Multiply by the residual gain after Conv2 | Absorb gain into Conv2 weights **and bias** |

Both rotation paths have an LRU cache limit of 64 rotations per input ciphertext. Static plans account for cache misses and are checked against observed evaluator calls. The existing `xinet_ckks_naive` already has B/D/H/G enabled; it is not the all-off arm.

![Direct diagonal rotations and BSGS grouping](../figures/figure_54x-8.png)

The illustration uses a small group; the actual BSGS base is 128.

![Product-wise versus group-wise rescaling](../figures/figure_64x-8.png)

D affects only linear operators, not the HerPN or residual-gain rescale schedule. Delayed rescaling reduces calls, not the depth of a linear operator.

![HerPN basis and normalization operations folded into a quadratic](../figures/figure_74x-8.png)

H=0 is a modular eval-mode baseline: square (+1 level), Hermite basis scaling (+1), basis BN scaling (+1), basis weight (+1), and gamma (+1) on its longest path. Constants such as square roots and reciprocals are computed in plaintext. It is not claimed to be the minimum-depth implementation of every possible unfolded representation. H=1 uses two levels. Folding is algebraically equivalent to the trained HerPN under fixed statistics, up to rounding.

![Residual gain folded into the second convolution](../figures/figure_84x-8.png)

G=0 adds one level at each of the three residual blocks. H and G are independent; neither is ordinary Conv–BN folding.

| H | G | Full-model final level |
|---|---|---:|
| 0 | 0 | 50 |
| 0 | 1 | 47 |
| 1 | 0 | 32 |
| 1 | 1 | 29 |

## Build and prepare

Install the main project's Python environment first, as described in the [root README](../README.md). Additional plotting dependencies are listed in [requirements.txt](requirements.txt). The C++ backend requires Linux/WSL, CMake ≥ 3.16, a C++17 compiler, OpenMP, and **OpenFHE 1.5.0 exactly**, built with native 64-bit integers and MATHBACKEND=4.

Run all commands from the repository root, with the project Python environment activated. On Windows, the runner invokes `wsl -d Ubuntu` for C++ build/execution; that distribution must have OpenFHE and the build tools installed. On Linux, it runs directly. The runner sets two CPU threads and disables CUDA for backend jobs.

```bash
python -m pip install -r ablation/requirements.txt
python ablation/run.py build
```

This builds `ablation/build/xinet_ablation`. For an OpenFHE installation outside the default CMake search path, configure it manually in Linux/WSL:

```bash
cmake -S ablation/cpp -B ablation/build -DCMAKE_BUILD_TYPE=Release -DOpenFHE_DIR=/path/to/install/lib/OpenFHE
cmake --build ablation/build -j 2
```

Prepare the two-face experiment with the training checkpoint produced by the main pipeline:

```bash
python ablation/run.py prepare --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/last.pt --images assets/celeba_2400/val/166936.jpg assets/celeba_2400/val/168943.jpg --output artifacts/ablation_example/payload
```

**Use `last.pt`, not `final.pt`.** The original BN statistics and unfolded residual gains are needed to evaluate H/G independently. The tool deliberately rejects an already folded export. The matching preserved training checkpoint is stored at `models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/last.pt`, as used in the examples. These weights and CelebA images are local assets, not included in Git; use your own images if needed.

Preparation converts the model to FP64 before folding, stores references for all four H/G combinations, and verifies folding parity. It does not overwrite the checkpoint. `weights.bin` contains small ordinary FP64 tensors, not a CKKS-encoded weight cache. FP64-folded coefficients need not have the same rounding as the separately exported FP32 `final.pt`.

## Run the experiments

Every output directory must be new. The commands below use distinct directories. Defaults in [factorial.json](configs/factorial.json) are two input samples from the prepared payload, three repeats, fixed-seed shuffled execution order, and fresh independent keys in a separate subprocess per run. The CLI supports any payload sample count; two is the recorded protocol.

### Planning and plaintext/packing validation

```bash
python ablation/run.py plan --payload artifacts/ablation_example/payload --output artifacts/ablation_example/plans
python ablation/run.py validate --payload artifacts/ablation_example/payload --output artifacts/ablation_example/validation
```

`plan` creates contexts and records actual Q/P parameters, security settings, counts, and estimated key memory without generating keys. `validate` checks direct FP64 arithmetic, PyTorch references, and SIMD packing without encrypted inference.

### Full model: delayed rescaling

```bash
python ablation/run.py benchmark --payload artifacts/ablation_example/payload --output artifacts/ablation_example/full_folded --depth 30 --arms B1D0H1G1 B1D1H1G1
```

### BSGS and delayed rescaling: two linear layers

```bash
python ablation/run.py micro --payload artifacts/ablation_example/payload --output artifacts/ablation_example/stem --scope stem --depth 10 --arms B0D0H1G1 B0D1H1G1 B1D0H1G1 B1D1H1G1
python ablation/run.py micro --payload artifacts/ablation_example/payload --output artifacts/ablation_example/reduce32 --scope reduce32 --depth 10 --arms B0D0H1G1 B0D1H1G1 B1D0H1G1 B1D1H1G1
```

### HerPN and residual gain folding

```bash
# Activation alone, with a common modulus chain
python ablation/run.py micro --payload artifacts/ablation_example/payload --output artifacts/ablation_example/activation_ckks --scope act32 --depth 10 --arms B1D1H0G1 B1D1H1G1

# First residual block, with a common modulus chain
python ablation/run.py micro --payload artifacts/ablation_example/payload --output artifacts/ablation_example/folding --scope body.0 --depth 10 --arms B1D1H0G0 B1D1H0G1 B1D1H1G0 B1D1H1G1

# First residual block, with depth budgets adjusted to each variant
python ablation/run.py profiles --payload artifacts/ablation_example/payload --output artifacts/ablation_example/folding_native
```

`micro` obtains the selected layer/block's real plaintext feature input from the model and encrypts it at level 0. It does not include accumulated error or time from preceding encrypted layers. `profiles` uses budgets 9/8/6/5 for H0G0/H0G1/H1G0/H1G1. Ring dimension is 65,536 for these profiles, but Q chains differ; this is a deployment-parameter comparison, separate from a fixed-context factor comparison.

### Plaintext activation analysis and complete factorial

```bash
python ablation/run.py activation --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/last.pt --image-root assets/celeba_2400/val --limit 200 --output artifacts/ablation_example/activation_plain

# All 16 arms at common depth 51; resource-limited arms are recorded as skipped
python ablation/run.py benchmark --payload artifacts/ablation_example/payload --output artifacts/ablation_example/full_factorial

python -m pytest ablation/tests -q
```

For a short preliminary run, add `--samples 166936 --repeats 1` to `benchmark` or `micro`. The default timeout is 7,200 seconds per backend invocation and can be changed with `--timeout-seconds`. Windows timeouts execute inside WSL to terminate the worker and its descendants. No cross-arm paired-key comparison is claimed.

## Results

All encrypted results below use the **Student model**, two faces (`166936`, `168943`), an i7-12700F, two CPU threads, and OpenFHE 1.5.0. The study completed **120 formal encrypted runs**, all passing precision and explicit operation-count checks. This count excludes initial smoke tests and additional context checks.

Each arm has six runs (two images × three repeats). Times are medians; RSS and errors are maxima across the six runs. `Online` below means the sum of server segments **excluding streamed public preparation**, not latency with a resident encoded-weight cache. `Wall` includes preparation. Setup/key generation and client encryption/decryption are separate. Memory is process peak RSS, including keys and reference computation.

### Full-model delayed rescaling

B=H=G=1, identical Q/P chain, N=65,536, 32,768 slots, depth budget 30, 40-bit scale, 60-bit first modulus, HYBRID with three digits, FLEXIBLEAUTO, and `HEStd_128_classic`. Errors are raw output pixel units against the same-variant direct FP64 reference.

| Rescaling | Online (s) | Wall (s) | Peak RSS (GiB) | Max absolute error | Max RMSE | Final level |
|---|---:|---:|---:|---:|---:|---:|
| Every product: D0 | 577.991 | 805.616 | 6.603 | 0.010348 | 0.000296 | 29 |
| After accumulation: D1 | 264.283 | 490.692 | 6.603 | 0.011016 | 0.000278 | 29 |

Delayed rescaling gives **2.187×** online and **1.642×** wall-time speedups. Explicit rescale calls fall from 15,256 to 740; final level remains 29.

### BSGS × delayed rescaling

H=G=1, common depth budget 10, N=65,536. The last column is maximum absolute **feature error × 127.5**, not a final-image pixel error.

| Scope | B | D | Online (s) | Wall (s) | Peak RSS (GiB) | Max scaled feature error |
|---|---|---|---:|---:|---:|---:|
| `stem`: 3×3 convolution | 0 | 0 | 9.803 | 12.940 | 1.414 | 0.001050 |
| `stem` | 0 | 1 | 5.835 | 9.011 | 1.415 | 0.000953 |
| `stem` | 1 | 0 | 11.251 | 14.388 | 0.684 | 0.003645 |
| `stem` | 1 | 1 | 8.042 | 11.215 | 0.684 | 0.002362 |
| `reduce32`: 1×1 convolution | 0 | 0 | 13.892 | 15.745 | 5.871 | 0.000957 |
| `reduce32` | 0 | 1 | 11.189 | 13.041 | 5.872 | 0.001569 |
| `reduce32` | 1 | 0 | 7.034 | 8.861 | 1.228 | 0.003037 |
| `reduce32` | 1 | 1 | 4.679 | 6.520 | 1.228 | 0.003203 |

For `reduce32`, rotations fall from 194 to 25. BSGS alone gives **1.975×**, delayed rescaling alone **1.242×**, and both together **2.969×** online speedup. For `stem`, rotations increase from 34 to 44 and BSGS is slower, although it reduces key/process memory. These are layer-specific effects, not full-model speedups.

### HerPN folding alone

`act32`, common depth budget 10, B=D=G=1. Error units are feature values × 127.5.

| H | Online (s) | Wall (s) | Peak RSS (GiB) | Max scaled feature error | Final level |
|---|---:|---:|---:|---:|---:|
| 0 | 0.504 | 0.670 | 0.204 | 0.000144 | 5 |
| 1 | 0.280 | 0.336 | 0.211 | 0.000156 | 2 |

Folding gives **1.798×** online speedup for this activation and reduces consumed levels from five to two.

### HerPN folding × residual gain folding

First residual block (`body.0`), B=D=1. Compare the fixed chain and depth-adjusted chains separately:

| H | G | Fixed-depth-10 online (s) | Fixed-depth-10 wall (s) | Adjusted budget | Adjusted online (s) | Adjusted wall (s) | Adjusted peak RSS (GiB) | Final level |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 38.317 | 68.948 | 9 | 34.267 | 60.497 | 2.296 | 8 |
| 0 | 1 | 38.033 | 68.620 | 8 | 28.815 | 53.397 | 1.986 | 7 |
| 1 | 0 | 42.370 | 76.466 | 6 | 23.255 | 45.845 | 1.635 | 5 |
| 1 | 1 | 42.807 | 76.880 | 5 | 19.233 | 39.018 | 1.329 | 4 |

At fixed depth 10, all arms peak at 2.468 GiB and HerPN folding makes the block slower: Conv2 operates with more remaining RNS limbs after the shallower activation. Gain folding's small timing difference must be interpreted alongside run variation. When depth savings are reflected in the starting modulus chain, combining both folds gives **1.782×** online speedup and lowers memory from 2.296 to 1.329 GiB. This is a block-level comparison with different Q chains, not an isolated fixed-context gain.

The maximum scaled feature error is 0.004142 across the fixed-chain block arms and 0.003044 across the depth-adjusted arms; every run passes the configured accuracy gates. Algebraically equivalent folding does not imply identical CKKS errors with independent keys and different operation schedules.

### Plaintext HerPN versus ReLU, and folding equivalence

On 200 validation faces, the same observed activation inputs are passed through ReLU and the learned HerPN. Errors here are in **activation units**, not pixels.

| Layer | HerPN vs ReLU RMSE | HerPN vs folded polynomial max error, FP64 |
|---|---:|---:|
| `act64` | 0.363239 | 3.275e-15 |
| `act32` | 0.352027 | 2.692e-15 |
| `body.0.act` | 0.352847 | 3.553e-15 |
| `body.1.act` | 0.373075 | 3.997e-15 |
| `body.2.act` | 0.326530 | 4.441e-15 |
| `dec_act` | 0.356632 | 2.998e-15 |

ReLU differences describe the learned activation's shape; they are not HerPN folding errors or teacher-output image fidelity. On the two fixed faces, whole-model folding differences were at most **5.237e-13 pixel in FP64** and **0.001972 pixel in FP32**. The FP64 path folds after conversion to double precision.

### Complete factorial: planned, but not executed

At common depth budget 51, OpenFHE selects N=131,072. Conservative key-memory estimates were 16.76 GiB with BSGS and 171.39 GiB without BSGS, exceeding the configured 12 GiB limit. All **96 planned full-factorial runs** (16 arms × two inputs × three repeats) were skipped **before key generation**. These are not observed OOM failures or latency measurements.

The runnable full-model D comparison and the layer/block experiments above supply the measured results. They do not establish an end-to-end speedup for every individual factor or for all four factors against a fully unoptimized full model. Do not multiply speedups from different scopes or Q chains.

## Resource handling, outputs, and interpretation

The default key-memory gate uses `(rotations+1) * 2 * digits * (Q limbs+P limbs) * N * 8`. It is a conservative key estimate, not measured RSS or a guarantee on total memory. Plans record actual Q/P parameters and verify common contexts within a fixed-context experiment. `--max-key-gib` changes the gate; raise it only when the machine has suitable resources. Exit code 2 means some runs were skipped or failed; their records are retained.

| Output | Contents |
|---|---|
| `protocol.json` | Hashes of sources, inputs, checkpoint and binary; execution order and individual status |
| `plans.json`, `plans/*/plan.json` | Actual parameters, levels, counts, keys, and memory estimates |
| `runs/*/metrics.json` | Preparation/wall/online times, RSS, raw errors, and precision verdict |
| `runs/*/layers.jsonl` | Stage times, levels, and cumulative operation counts |
| `runs/*/decrypted.f64` | Raw output before clipping |
| `report/summary.csv`, `summary.json`, `REPORT.md` | Aggregates including failures and skipped conditions |
| `native_protocol.json` | Profile budgets and shuffled execution across depth-adjusted arms |

`benchmark` and `micro` generate reports automatically. To regenerate an aggregate in a new directory:

```bash
python ablation/run.py report --runs artifacts/ablation_example/full_folded --output artifacts/ablation_example/full_folded_report_copy
```

Precision gates are raw max error < 0.1 pixel and RMSE < 0.01 pixel against same-variant direct FP64 output; all-folded FP64 references are also compared. Microbenchmarks apply the 127.5 conversion only for a consistent numerical scale, not to claim visual output error. Operation counts are explicit evaluator API calls, not every internal OpenFHE kernel or automatic level-alignment operation.

Activation MAE/RMSE/max use all observed elements. Distribution summaries such as p99 use 32 fixed spatial samples per image/channel. Uniform-grid analysis over [-1,1], [-2,2], [-4,4], and [-8,8] is also saved. These analyses do not establish stability for arbitrary inputs.

## CPU rotation-key budget: 43 versus 13

This separate experiment keeps the full Spaghetti 3k model and the optimized
CPU arithmetic path fixed. It compares the original 43 direct rotation keys
against 13 keys for `±1, ±2, ±4, ±128, ±256, ±512, 16384`, modulo 32,768 slots.
Required rotations are composed from at most four basis rotations. Within a
batch, common prefixes are shared and each prefix hoists once for its children.
The reduced key set trades extra key switching for smaller evaluation keys.
It does not reduce the modulus chain, security target, or model depth.

The isolated `xinet_rotation_keys` target reuses the **CPU** adapter in
`ckks_fides/backend.h` and the shared streamed server. It is built without
`FX_FIDES` and does not use CUDA or FIDESlib. Original production commands still
use the 43-key path. Both policies in this comparison use the same fast encoder,
fused multiply-add, BSGS-128, HerPN/gain folding, delayed rescaling, and tile size 8.

```bash
python ablation/run.py build
python scripts/export_ckks.py --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt --images assets/celeba_2400/val/166936.jpg assets/celeba_2400/val/168943.jpg --output artifacts/rotation_example/payload
python ablation/rotation_keys.py --payload artifacts/rotation_example/payload --output artifacts/rotation_example/comparison --repeats 2

# Regenerate the validated report in a new directory
python ablation/rotation_report.py --runs artifacts/rotation_example/comparison --output artifacts/rotation_example/report_copy
```

Windows commands use the Python environment with PyTorch/NumPy and invoke the
OpenFHE 1.5.0 binary through WSL Ubuntu. Output directories must be new. The
default per-process timeout is 3,600 seconds. No multi-GiB key files or full
encoded-weight cache are saved.

The runner first verifies all 43 required offsets at levels 0, 9, 23 and 28,
through both single and batched paths (344 checks per policy). It then runs both
128×128 inputs twice per policy in an interleaved order, with independent fresh
keys and two CPU threads. It measures actual binary serialization sizes, setup
and encryption/decryption time, server wall time, preparation-excluded segments,
process peak RSS, physical rotation calls, and raw output error. Numerical gates
are max error <0.1 pixel and RMSE <0.01 pixel versus FP64. The reporter refuses
an incomplete comparison or mismatched cryptographic parameters.

Results are written to `comparison/report/REPORT.md`, `summary.json`, `runs.csv`,
and `tradeoff.svg`/`tradeoff.png`; individual setup, ciphertext-size, operation-count,
layer-timing and raw-output records remain under `comparison/runs/`.

### Measured rotation-key comparison (2026-12-09)

On the i7-12700F with OpenFHE 1.5.0 under WSL2, all **eight full-network runs**
(two inputs × two repeats × two policies) passed the precision and operation-count
gates. All **688 rotation checks** also passed. Times below are medians; memory
and errors are maxima. These measurements use the fast encoder and fused
multiply-add path, unlike the standard-encoder factor study above: compare the
two rows within this experiment when assessing the key-count effect.

| Metric | 43 direct keys | 13 basis keys |
|---|---:|---:|
| Serialized rotation keys (GiB) | 4.913407 | 1.485452 |
| Context + evaluation keys (GiB) | 5.027678 | 1.599723 |
| Key generation (s) | 12.7953 | 4.2440 |
| Server online segments, preparation excluded (s) | 157.0314 | 221.4629 |
| Server wall, preparation included (s) | 284.2621 | 348.8879 |
| Peak process RSS (GiB) | 6.3365 | 2.9292 |
| Physical rotation calls per image | 946 | 1,574 |
| Worst max error versus FP64 (pixel) | 0.01238000 | 0.02868695 |
| Worst RMSE versus FP64 (pixel) | 0.00029394 | 0.00079695 |

Using 13 keys reduces serialized rotation-key bytes by **69.77%**, session
context/evaluation-key bytes by **68.18%**, and peak process memory by **53.77%**.
Online time increases by **41.03%**; server wall time increases by **22.73%**.
The rotation/addition phase grows from 92.60 to 158.71 seconds, while plaintext
preparation remains approximately 127.5 seconds. This is a memory/communication
trade-off, not an inference speed optimization.

The context itself is only 2,109 bytes. Relinearization keys remain 122,695,729
bytes; input/output ciphertext arrays remain 65,018,237 / 4,197,481 bytes. These
are actual binary serialization sizes, not network timings or compressed sizes.
Session totals exclude the client-only secret key and optional public key.

Online ranges were 154.99–159.46 seconds (43 keys) and 220.75–225.95 seconds
(13 keys). Another CPU workload was present, so retain these ranges when citing
the results. Each run uses fresh independent keys. Both policies retain the
same Q/P chains, security parameters, model, and final level 29. No GPU or full
encoded-weight cache was used.

The local result bundle is
`artifacts/rotation_keys_20261209_v1/comparison/`, including the report, plots,
per-run CSV, per-layer CSV, raw outputs, and provenance records. Existing model
files and the default 43-key production path are preserved.

To run only the 13-key full-model path in Linux/WSL after exporting a payload:

```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= ./ablation/build/xinet_rotation_keys run 13 artifacts/rotation_example/payload/weights.bin artifacts/rotation_example/payload/166936.bin artifacts/rotation_example/single13
```

Use `43` instead of `13` for the original direct-key policy. Each output
directory must be new; the executable writes the measured key sizes and full
inference metrics without saving the large keys themselves.

### One image including communication at 100 Mbps: initial 13–43-key estimate

This initial search kept all 13 basis keys. Its minimum was therefore a boundary
result, **not a minimum over smaller budgets**. The expanded search below
supersedes it for selecting a one-image key budget; the original measurements
and estimate files are retained.

`rotation_estimate.py` answers a different question from session amortization:
which key budget minimizes the **first and only image request**, when a new key
set must be generated and uploaded? It uses 100 Mbps = 12,500,000 bytes/second
of payload throughput in both directions, with serial transfer/computation.

The model is:

`T = context creation + key generation + (context/evaluation keys + input/output ciphertexts)/bandwidth + encryption/decryption + inference`.

Each extra direct rotation key adds about **9.815 seconds** of transfer and
**0.285 seconds** of estimated key generation. It therefore needs to save about
**10.10 seconds of inference for this one image** to be worthwhile.

| Rotation keys | Key upload (s) | Inference excluding preparation (s) | Single-image total excluding preparation (s) | Total including common preparation (s) |
|---|---:|---:|---:|---:|
| 13 | 137.42 | 221.46 | 369.42 | 496.99 |
| 14 | 147.23 | 211.70 | 369.75 | 497.32 |
| 15 | 157.05 | 201.93 | 370.09 | 497.66 |
| 19 | 196.31 | 186.15 | 394.71 | 522.28 |
| 25 | 255.20 | 173.61 | 442.77 | 570.34 |
| 31 | 314.09 | 165.52 | 495.28 | 622.85 |
| 43 | 431.87 | 157.03 | 607.99 | 735.57 |

**All total times are estimates, not measured network requests.** Only the
13/43 full-inference endpoints above were measured end to end on the CPU.
Intermediate budgets use the actual 946-call rotation schedule and fresh CPU
probes of hoisting, fast rotation, and ordinary rotation at its 24 used levels
(one warm-up plus three timed trials per level). The inferred rotation-cost
difference is calibrated to the measured 13/43 inference difference. Key bytes
and generation costs are interpolated; common client and preparation terms use
pooled measured medians to avoid assigning unrelated run noise to a key budget.

Within the searched family, **13 keys has the lowest point estimate**, but
**13–15 keys are effectively tied**: their total difference is less than one
second. Sensitivity cases using observed endpoint extrema and individual probe
trials select either 13 or 15 keys. They are not confidence intervals. The first
two added direct keys are 16,256 and 16,512; their estimated inference savings
nearly offset their transfer cost. A unique optimum needs focused full-model
measurements of these near-tied candidates.

The search retains the original 13-key basis and greedily adds keys from the
43-key set. Composed routes merge subsets of the original basis steps and share
prefixes within batches. It is **not an exhaustive search of all subsets or key
counts below 13**. No multi-GiB key files, actual network traffic, or full encoded
weight cache are generated. RTT, TCP/TLS framing, serialization/deserialization,
and service scheduling are excluded. Adding the common 127.57-second public
preparation term does not change the ranking.

```bash
python ablation/run.py build
# Run in Linux/WSL; use the existing folded binary payload from export_ckks.py.
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= ./ablation/build/xinet_rotation_schedule artifacts/rotation_keys_20261209_v1/payload/weights.bin artifacts/one_image_example/profile
python ablation/rotation_estimate.py --profile artifacts/one_image_example/profile --baseline artifacts/rotation_keys_20261209_v1/comparison --output artifacts/one_image_example/report --mbps 100
```

The local estimate and its plots, all 31 budget rows, selected keys/routes, cost
probe samples, and sensitivity cases are under
`artifacts/rotation_tradeoff_20261209_v1/single_image/` and its sibling `profile/`.

### Expanded one-image search: 1–43 rotation keys

`rotation_lowkeys.py` and `xinet_rotation_search` remove the mandatory 13-key
basis. The same Spaghetti 3k model, 128×128 input, two CPU threads, OpenFHE
parameters, rotation schedule, and measured primitive costs are used. The
objective includes fresh key generation, context creation, client encryption
and decryption, all required context/evaluation-key and ciphertext traffic,
and one server inference. At 100 Mbps, the point estimate is **7 keys**:

| Keys | Key generation (s) | All payload traffic (s) | Inference, preparation excluded (s) | Total, preparation excluded (s) |
|---|---:|---:|---:|---:|
| 3 | 1.39 | 44.80 | 825.83 | 872.78 |
| 4 | 1.68 | 54.61 | 355.52 | 412.57 |
| 5 | 1.96 | 64.43 | 288.77 | 355.92 |
| 6 | 2.25 | 74.25 | 251.08 | 328.33 |
| **7** | **2.53** | **84.06** | **228.76** | **316.11** |
| 8 | 2.82 | 93.88 | 220.52 | 317.97 |
| 9 | 3.10 | 103.69 | 212.51 | 320.06 |
| 10 | 3.39 | 113.51 | 202.70 | 320.35 |
| 13, reselected keys/routes | 4.24 | 142.95 | 192.92 | 340.87 |
| 43, original direct keys | 12.80 | 437.41 | 157.03 | 607.99 |

The total also includes approximately 0.756 seconds of context creation and
client encryption/decryption. Adding the common measured preparation median
(127.57 seconds) gives **443.69 seconds** for the 7-key estimate. The old fixed
13-key basis gives 369.42 seconds excluding preparation; it is different from
the reselected 13-key row above.

The selected canonical offsets are
`[1, 128, 384, 16000, 16256, 16384, 32766]` modulo 32768. In particular,
32766 means a rotation by −2. These routes use 1,615 physical rotations for
946 logical requests and at most seven component rotations per route. Key
selection and shared routes matter in addition to the number of keys.

The candidate pool is the original 43 required offsets. The planner enumerates
all one-key/two-key subsets using full-slot routes, all bounded spatial subsets
of ±1…±7, and all 6,474,540 channel-generator subsets of sizes 1…8 in the
256-position channel group. Larger channel sets use additions and exchanges.
Full-slot additions/exchanges also check mixed spatial/channel routes, with
exchanges at budgets 3…14. This is **not a proof of a global optimum** over all
possible offsets, subsets, path orderings, or hoisting strategies.

All 12 sensitivity scenarios based on the existing primitive trials and
13/43-key timing ranges select seven keys. However, eight keys is only 1.86
seconds behind, and 7–10 keys lie within 4.24 seconds. These differences are
small relative to system-load and cost-model uncertainty. Very small budgets
are only screened by the cost model: one/two keys require extreme composition
chains and have no full-network precision guarantee.

To reproduce the estimate after collecting the profile and baseline above:

```bash
python ablation/run.py build
python ablation/rotation_lowkeys.py prepare --profile artifacts/rotation_tradeoff_20261209_v1/profile --output artifacts/lowkeys_example/search_input.txt
# Run this executable in Linux/WSL. The last argument enumerates channel sets through size 8.
./ablation/build/xinet_rotation_search artifacts/lowkeys_example/search_input.txt artifacts/lowkeys_example/search.jsonl 8
python ablation/rotation_lowkeys.py report --search artifacts/lowkeys_example/search.jsonl --profile artifacts/rotation_tradeoff_20261209_v1/profile --baseline artifacts/rotation_keys_20261209_v1/comparison --output artifacts/lowkeys_example/estimate --mbps 100
# Validate the selected explicit routes on one actual encrypted image, CPU only.
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= ./ablation/build/xinet_rotation_policy run artifacts/lowkeys_example/estimate/policies/keys7.txt artifacts/rotation_keys_20261209_v1/payload/weights.bin artifacts/rotation_keys_20261209_v1/payload/166936.bin artifacts/lowkeys_example/validation7
python ablation/rotation_lowkeys.py report --search artifacts/lowkeys_example/search.jsonl --profile artifacts/rotation_tradeoff_20261209_v1/profile --baseline artifacts/rotation_keys_20261209_v1/comparison --output artifacts/lowkeys_example/report --mbps 100 --validation artifacts/lowkeys_example/validation7
```

Report and validation output directories must be new. The report independently
checks every selected route and native/Python cost agreement at all 43 budgets.
The validation executable counts real binary-serialized bytes without saving
large key files, compares decrypted outputs to FP64/FP32 references, and checks
operation counts and final level. The original 13/43 benchmark and production
CPU/GPU implementations remain unchanged.

As above, communication is a **payload-throughput estimate**, not an actual
network transfer. RTT, framing, serialization/deserialization CPU time, and
overlap are excluded. The client secret key is never uploaded; this evaluator
does not need the public encryption key on the server. Results are under
`artifacts/rotation_below13_20261209_v1/`.

One complete CPU validation of the selected **7-key** policy on input 166936
passed the unchanged precision gates (max error < 0.1 pixel; RMSE < 0.01 pixel):

| Validation metric | Measured value |
|---|---:|
| Context + evaluation keys | 981,541,435 bytes |
| All transmitted payloads, including input/output ciphertexts | 1,050,757,153 bytes |
| Key generation | 2.7820 s |
| Encryption / decryption | 0.3183 / 0.0365 s |
| Server online segments, preparation excluded | 226.9089 s |
| Server wall, preparation included | 351.7157 s |
| Peak process RSS | 2.243 GiB |
| Max error / RMSE versus FP64 | 0.02173193 / 0.00067254 pixel |

The measured online time is 0.81% below the prediction. Key/ciphertext sizes and
the predicted 1,615 physical rotations / 246 explicit hoists match exactly; the
final level remains 29. Adding **modeled** communication (84.0606 seconds) to
the measured context, keygen, client and server times gives **314.52 seconds**
excluding preparation, or **439.33 seconds** including it. These are sums of
measured compute and estimated network time, not measured network requests.
This single validation supports the 7-key candidate but cannot establish a
statistically significant advantage over nearby budgets. Another CPU workload
was present. The checkpoint and payload hashes match the preserved manifest.

The final local report is
`artifacts/rotation_below13_20261209_v1/report/REPORT.md`; its sibling
`summary.json`, `curve.csv`, `curve.svg`, `curve.png`, and `policies/` retain the
full 1–43 curve and selected routes. Raw validation records are in
`artifacts/rotation_below13_20261209_v1/validation_keys7/`.
