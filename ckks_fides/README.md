# Optional optimized GPU inference (FIDESlib)

This adapter evaluates the same folded 128x128 c64 student as the two CPU versions
in [ckks/](../ckks/README.md). Shared graph/packing/context headers come from that
directory; local `cpu_primitives.h` supplies the streamed CPU comparison primitives.
The CUDA arithmetic and model graph are unchanged by the repository cleanup.
Experiment-specific scheduling and historical report scripts are no longer part
of the public execution path. Build and run directly with an exported payload.

## Environment and build

Tested backend: FIDESlib 2.2.0 at commit
`ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad`, its patched OpenFHE 1.6.1,
CUDA 12.8, Linux/WSL and RTX 3060 (SM86). The CPU comparison uses OpenFHE 1.5.0.
These are different complete backend paths, so a speed comparison does not isolate
the GPU hardware alone.

With a working NVIDIA driver, C++ toolchain, CMake >=3.25.2, Git and Python 3.12
(the setup script uses tar extraction filters), run from the repository root:

```bash
python3 ckks_fides/build.py --prepare-env
```

Dependencies and binaries are placed under `~/fhe-xinet-fides-v1`. No driver or
system OpenFHE installation is replaced. The CPU adapter requires an existing
OpenFHE 1.5.0 installation at `/usr/local/lib/OpenFHE`. The pinned setup targets
SM86; adapt its architecture setting for another GPU and revalidate.
`python3 ckks_fides/build.py` only builds against already prepared dependencies.
Neither command launches GPU inference or requires historical experiment files.

For manually installed dependencies, `CMakeLists.txt` accepts `FX_FIDES=ON`,
`fideslib_DIR`, `OpenFHE_DIR` and `CUDAToolkit_ROOT`.

## Execute

Prepare `artifacts/ckks_payload` using `scripts/export_ckks.py` as described in the
root README. These commands immediately use the selected hardware; there is no
background idle-wait scheduler. Run them when the GPU is available.

```bash
export OMP_NUM_THREADS=2
~/fhe-xinet-fides-v1/app-gpu/xinet_streamed micro artifacts/ckks_payload/weights.bin artifacts/fides_micro
~/fhe-xinet-fides-v1/app-gpu/xinet_streamed run artifacts/ckks_payload/weights.bin artifacts/fides_run artifacts/ckks_payload/astronaut.bin --tile=8
~/fhe-xinet-fides-v1/app-cpu150/xinet_streamed run artifacts/ckks_payload/weights.bin artifacts/streamed_cpu_run artifacts/ckks_payload/astronaut.bin --tile=8
```

Every output directory must be new. Multiple input payloads may follow the output
path. `micro` checks primitives; `run` performs the full 28-stage graph, writes raw
outputs, per-stage records, setup and timing/error/memory metrics. A `--stop=N`
diagnostic evaluates a graph prefix and must not be reported as full inference.

## Preparation and online timing

Public diagonal construction and weight/bias/polynomial encoding are measured in
`preparation_seconds`. At most eight convolution plaintexts are staged at once,
then released. No complete encoded-weight cache is written to disk or retained.

`online_segment_seconds = server_wall_seconds - preparation_seconds`.

Online segments include ciphertext operations, weight/input/output transfers,
allocation and synchronization. Encoding is performed between online segments and
repeated for each image. This is an emulation of separately prepared weights,
not measured continuous latency with a resident cache. Report both actual server
wall time and preparation-excluded time. Client encryption, decryption, context
and keys are recorded separately. RSS includes keys; GPU device-wide usage can
include other processes.

The cryptographic parameters and fixed model constraints are documented in
[ckks/README.md](../ckks/README.md). Final output is decrypted only on the client
side of the local benchmark. No intermediate decryption or bootstrapping is used.
