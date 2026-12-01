# CKKS: Naive and Optimized

Both executables evaluate the same folded c64 student at 128x128, with three
residual blocks and six quadratic activations. They share `model.h` (graph),
`packing.h` (polyphase packing and BSGS), `encrypted.h` (standard operations and
context), and `io.h` (metrics). No trained weights are embedded in the binary.

| Version | Executable | Implementation |
|---|---|---|
| Naive baseline | `xinet_ckks_naive` | `naive.cpp`, standard OpenFHE encoding and separate multiply/add |
| Optimized | `xinet_ckks` | `main.cpp`, `optimized.h`, custom public-weight encoding and fused multiply-add |

“Naive” means before the custom encoder/FMA optimizations. It already uses SIMD
packing, BSGS and rotation precomputation. It is not one ciphertext per scalar.
The baseline entry point is restored from the preserved original implementation,
using the active shared headers. The existing optimized arithmetic is unchanged.
The [FIDESlib adapter](../ckks_fides/README.md) is an optional optimized GPU path.

## Build

Use Linux/WSL, CMake >=3.16 and OpenFHE **1.5.0**, configured with native 64-bit
integers, MATHBACKEND=4 and OpenMP. The custom encoder depends on this version.
Run from the repository root:

```bash
cmake -S ckks -B ckks/build -DCMAKE_BUILD_TYPE=Release
cmake --build ckks/build -j 2
export OMP_NUM_THREADS=2
```

## Prepare and verify inputs

Use any exported `final.pt` matching the fixed graph; both styles use the same
architecture. This example assumes the baseline training described in the root
README has completed. `--images` accepts several paths with unique file stems.

```bash
python scripts/export_ckks.py --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt --images assets/astronaut.png --output artifacts/ckks_payload
ckks/build/xinet_ckks_naive plan artifacts/ckks_payload/weights.bin artifacts/ckks_plan
ckks/build/xinet_ckks_naive plain artifacts/ckks_payload/weights.bin artifacts/ckks_plain artifacts/ckks_payload/astronaut.bin
ckks/build/xinet_ckks_naive verify artifacts/ckks_payload/weights.bin artifacts/ckks_packing artifacts/ckks_payload/astronaut.bin
ckks/build/xinet_ckks micro artifacts/ckks_payload/weights.bin artifacts/ckks_micro
```

`plain` compares direct C++ FP64 inference with PyTorch FP64. `verify` checks all
28 packed graph stages against direct arithmetic. `micro` checks representative
encoded weight diagonals at every linear layer's level and fused multiply-adds
against standard OpenFHE at the RNS coefficient level. These checks do not replace
full encrypted inference. Select a new output directory for every command.

## Encrypted inference

```bash
ckks/build/xinet_ckks_naive encrypted artifacts/ckks_payload/weights.bin artifacts/ckks_naive_run artifacts/ckks_payload/astronaut.bin
ckks/build/xinet_ckks encrypted artifacts/ckks_payload/weights.bin artifacts/ckks_optimized_run artifacts/ckks_payload/astronaut.bin
```

Both write `setup.json` and, for each input, `layers.jsonl`, `metrics.json` and
`decrypted.f64`. Raw outputs are little-endian float64, shape (3,128,128), normalized
BGR. Errors are measured before display clipping. Metrics include the full server
wall time, client encryption/decryption, setup, operation counts and process peak
RSS. Peak RSS includes keys and is cumulative across images in a single process.
Both CPU versions include streamed weight encoding in server time. Do not treat
that measurement as an offline-encoding-excluded online latency.

The optimized `fused` mode retains standard encoding while enabling fused
multiply-add; it is a diagnostic option, not a third student model.

## Fixed cryptographic graph

RNS-CKKS: N=65,536, slots=32,768, depth budget=30, first modulus=60 bits,
scale=40 bits, HYBRID key switching with three large digits, FLEXIBLEAUTO,
uniform ternary secret and HEStd_128_classic. Expected final level=29 with two
ciphertexts and scale degree=1. No bootstrapping or intermediate decryption.
The public-weight cache is streamed rather than materialized in full.

The local executable holds client key generation/encryption/decryption and server
inference in one process. `Server` receives no secret key. This is an inference
implementation with logical client/server separation, not a deployed network API.
Changing activation count, channel width, image size or CKKS parameters requires
updating and validating the C++ graph and packing.
