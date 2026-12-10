# GPU CKKS inference with FIDESlib

This C++ adapter evaluates the same **folded Spaghetti c64 HerPN 3,000-step student at 128 × 128** as the [CPU implementation](../ckks/README.md). It reuses the graph, packing, BSGS layout, and CKKS context definitions from `ckks/`. It provides both a FIDESlib GPU executable and a streamed OpenFHE CPU executable with matching timing categories.

![The shared FHE-friendly student evaluated by both backends](../figures/figure_44x-8.png)

The student has three residual blocks and six folded quadratic activations. Weights remain plaintext; inputs, intermediate features, and outputs remain encrypted during server evaluation. There is no bootstrapping or intermediate decryption. Python is used for setup and payload export; encrypted inference runs in C++ using FIDESlib/CUDA.

## Libraries and implementation

| Component | Tested version / role |
|---|---|
| [FIDESlib](https://github.com/CAPS-UMU/FIDESlib) | 2.2.0, pinned commit `ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad`; GPU CKKS arithmetic |
| [OpenFHE](https://github.com/openfheorg/openfhe-development) for GPU | 1.6.1 with FIDESlib's `deps/fideslib-1.6.1-compile.patch`; host context, keys, and encoding |
| OpenFHE for CPU comparison | 1.5.0, native 64-bit, MATHBACKEND=4, OpenMP |
| CUDA | 12.8 toolkit components from the 12.8.1 redistributable manifest |
| Hardware / OS | RTX 3060, compute capability 8.6 (SM86); Linux/WSL Ubuntu |

[backend.h](backend.h) maps common operations to FIDESlib or CPU primitives. [streamed.h](streamed.h) implements the shared inference schedule and preparation timing. [cpu_primitives.h](cpu_primitives.h) supplies the custom public-weight encoder and fused multiply-add for the CPU adapter. [main.cpp](main.cpp) handles setup, verification, inference, and output metrics.

Both paths use base-128 BSGS, rotation reuse, delayed rescaling, HerPN folding, and residual gain folding. The CPU path uses fused multiply-add; the GPU path uses separate GPU multiply/add operations. Consequently, measured speedups compare complete implementation paths, not the isolated effect of hardware or one library version.

## Build

Run from the repository root in **Linux/WSL**, not a native Windows Python shell. Requirements:

- Working NVIDIA driver with GPU access from Linux/WSL.
- C++20 compiler, CMake ≥ 3.25.2, OpenMP, Git, and Python 3.12 for the setup helper.
- An existing OpenFHE 1.5.0 CPU installation at `/usr/local/lib/OpenFHE` for the CPU comparison build.

```bash
python3 ckks_fides/build.py --prepare-env
```

[prepare_env.py](prepare_env.py) downloads CUDA components, checks their hashes, checks out the pinned FIDESlib commit, patches a separate OpenFHE 1.6.1 source tree, and builds dependencies under `~/fhe-xinet-fides-v1`. [build.py](build.py) then produces:

```text
~/fhe-xinet-fides-v1/
  app-cpu150/xinet_streamed   # OpenFHE 1.5.0 CPU adapter
  app-gpu/xinet_streamed      # FIDESlib / OpenFHE 1.6.1 GPU adapter
  openfhe-install/            # Isolated patched OpenFHE installation
  fides-install/              # Isolated FIDESlib installation
  cuda-12.8/                  # Local toolkit components
```

The helper does not replace the driver or system OpenFHE installation and does not launch inference. Once dependencies exist, rebuild only the adapters with:

```bash
python3 ckks_fides/build.py
```

The dependency setup is pinned to `FIDESLIB_ARCH=86-real`. For another GPU, change that architecture setting and rebuild/revalidate. For manually installed dependencies, [CMakeLists.txt](CMakeLists.txt) accepts `FX_FIDES=ON`, `fideslib_DIR`, `OpenFHE_DIR`, and `CUDAToolkit_ROOT`; for example, using the prepared prefix:

```bash
cmake -S ckks_fides -B ckks_fides/build-gpu -DFX_FIDES=ON -DCMAKE_BUILD_TYPE=Release -Dfideslib_DIR="$HOME/fhe-xinet-fides-v1/fides-install/share/fideslib/cmake" -DOpenFHE_DIR="$HOME/fhe-xinet-fides-v1/openfhe-install/lib/OpenFHE" -DCUDAToolkit_ROOT="$HOME/fhe-xinet-fides-v1/cuda-12.8"
cmake --build ckks_fides/build-gpu -j 2
```

The setup Python and the Python 3.10 model environment can be separate: they exchange exported files, not Python runtime objects.

## Export and execute

Prepare a payload using the installed Python model environment. This example uses the student produced by the [main training pipeline](../README.md):

```bash
python scripts/export_ckks.py --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt --images assets/astronaut.png --output artifacts/ckks_payload
```

Use the same payload for CPU and GPU. In Linux/WSL:

```bash
export OMP_NUM_THREADS=2
~/fhe-xinet-fides-v1/app-gpu/xinet_streamed micro artifacts/ckks_payload/weights.bin artifacts/fides_micro
~/fhe-xinet-fides-v1/app-gpu/xinet_streamed run artifacts/ckks_payload/weights.bin artifacts/fides_run artifacts/ckks_payload/astronaut.bin --tile=8
~/fhe-xinet-fides-v1/app-cpu150/xinet_streamed run artifacts/ckks_payload/weights.bin artifacts/streamed_cpu_run artifacts/ckks_payload/astronaut.bin --tile=8
```

Every output directory must be new. Multiple input payloads may follow the output path; filename stems must be unique. The recorded comparison used the preserved checkpoint now stored at `models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt` and the two faces `assets/celeba_2400/val/166936.jpg` and `168943.jpg`. Those local weights and images are not included in Git.

`micro` checks arithmetic primitives; `run` evaluates the full 28-stage graph. `--stop=N` evaluates only a prefix and must not be reported as full inference. `--tile` accepts 1–16 and defaults to 8; it limits staged convolution plaintexts, not the image batch size. Commands immediately use the selected hardware. The GPU backend selects device 0 among visible CUDA devices.

The fixed cryptographic settings are N=65,536, slots=32,768, depth budget=30, scale=40 bits, first modulus=60 bits, HYBRID with three large digits, FLEXIBLEAUTO, and `HEStd_128_classic`. Full inference ends at level 29 with two ciphertexts. See the [CPU graph specification](../ckks/README.md#fixed-cryptographic-graph) for constraints and counts.

## Public preparation versus online time

```text
online_segment_seconds = server_wall_seconds - preparation_seconds
```

Public diagonal construction and weight/bias/polynomial encoding are timed as preparation. The evaluator stages at most eight convolution plaintexts with the documented `--tile=8` setting, consumes them, and releases them. It repeats preparation for each image; it does not write or retain a complete encoded-weight cache.

The online segments include ciphertext arithmetic, weight format conversion/upload, input/output transfer, allocation, release, and synchronization. Client encryption/decryption and context/key/device setup are recorded separately. This is **streamed emulation of separately prepared weights**, not measured continuous service latency with a resident or disk-backed cache. Report actual server wall time alongside the preparation-excluded segments.

## Recorded CPU/GPU comparison

Student model; the same two 128 × 128 faces; i7-12700F with two CPU threads; RTX 3060 12 GB. One execution per input/backend was recorded on 2026-12-01. Times are two-input means; RSS, device usage, and errors are maxima. Errors use raw PyTorch FP32 outputs before clipping, in pixel units.

| Metric | Streamed CPU | FIDESlib GPU |
|---|---:|---:|
| Preparation-excluded segments | 169.304 s | 120.532 s |
| Public preparation | 139.154 s | 160.519 s |
| Actual server wall time | 308.458 s | 281.050 s |
| Host process peak RSS | 6.337 GiB | 6.930 GiB |
| Device-wide GPU high-water usage | — | 11.802 GiB |
| Maximum absolute error | 0.008554 | 0.019112 |
| Maximum per-image RMSE | 0.000259 | 0.001121 |

The GPU path is **1.405× faster** for online segments (28.81% less time) and **1.098× faster** for actual server wall time. Both paths met the recorded max-error < 0.1 pixel and RMSE < 0.01 pixel criteria. FP64 references were also checked.

GPU `weight_upload` averaged **91.595 s**, about 76% of online time. This category includes FIDESlib `LoadPlaintext` host RNS copying and representation conversion, not only PCIe transfer. A cache prebuilt in GPU-native format was not evaluated.

Host RSS includes keys and is a cumulative process high-water mark. GPU memory is device-wide usage sampled through CUDA and the measurement harness, so it can include background processes and driver allocations; it is not process-only VRAM. Measurements were made on a shared desktop, not a guaranteed idle GPU. There are no repeat-based confidence intervals. Library versions and CPU/GPU arithmetic paths differ, although graph, actual Q/P parameters, and counts were checked for agreement.

These timings are from the streamed adapter, a separate experiment from the naive/optimized table in `ckks/README.md`. Local source records are `artifacts/ckks_fides_20261201_v1/REPORT.md`, `BREAKDOWN.md`, `protocol.json`, and `audit.json`; they are excluded from Git. No new benchmark is implied by this documentation update.

## Output files

- `context.json`: backend and actual cryptographic context.
- `setup.json`: key/device setup time, rotation-key count, and setup memory.
- `<sample>/layers.jsonl`: per-stage wall/preparation/online time, levels, ciphertext count, and memory.
- `<sample>/metrics.json`: timing categories, raw FP32/FP64 errors, output level, counters, host RSS, and sampled device usage.
- `<sample>/decrypted.f64`: raw normalized BGR output, little-endian float64, shape `(3,128,128)`.

`micro` instead writes primitive checks to `micro.jsonl`. The local program retains the secret key only for client-side setup/encryption/final decryption; it is not supplied to the server evaluator.
