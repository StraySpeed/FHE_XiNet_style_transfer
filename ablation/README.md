# CKKS optimization ablation

An independent **CPU-only** experiment path for the Spaghetti c64 HerPN **3,000-step student**, with BN statistics frozen after step 1,000 and 128 × 128 inputs. It reuses graph/packing/I/O definitions from `ckks/` and builds a separate `xinet_ablation` executable. It does not modify the student, checkpoints, or production CPU/GPU evaluators.

The study separates BSGS, delayed rescaling, **HerPN folding**, and **residual gain folding**. RNS, NTT, packing, rotation hoisting, the standard OpenFHE encoder, and ordinary multiply/add remain common to all arms. The custom encoder and fused multiply-add in `ckks/optimized.h` are not enabled here.

## Experimental factors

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

**Use `last.pt`, not `final.pt`.** The original BN statistics and unfolded residual gains are needed to evaluate H/G independently. The tool deliberately rejects an already folded export. For the exact preserved measured model, substitute `models/aespa_freeze1000_v1/spaghetti/herpn_frozen/last.pt`. These weights and CelebA images are local assets, not included in Git; use your own images if needed.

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
