# FHE XiNet Style Transfer

Privacy-preserving neural style transfer through **knowledge distillation and RNS-CKKS inference**. A small student learns a pretrained XiNet teacher's output, then evaluates a complete 128 × 128 image-to-image network on encrypted inputs using CPU or GPU backends.

This project is a fork of [AlbertoAncilotto/XiNet_style_transfer](https://github.com/AlbertoAncilotto/XiNet_style_transfer), the original authors' repository. The upstream `transformer.py` and public ONNX checkpoints are preserved. Checkpoint conversion, student models, distillation, and encrypted inference are maintained separately. The pinned upstream checkpoint revision is `486a9b72dccb280dce9b06170e6d86f9ada4f375`.

**The reported model is the Spaghetti c64 HerPN student trained for 3,000 steps, with BN statistics frozen after step 1,000.** The tools also support the public Picasso checkpoint; results below concern only the selected Spaghetti student.

![Client sends an encrypted image and evaluation keys; server returns an encrypted stylized image](figures/figure_14x-8.png)

The server evaluates encrypted images using plaintext model weights and evaluation keys. The client keeps the secret key and decrypts the result. No bootstrapping or intermediate decryption is used. The executables are local benchmarks with logical client/server separation, not a deployed network service. Model weights are not encrypted in this design.

## Repository guide

| Component | Location | Purpose |
|---|---|---|
| Original XiNet | [transformer.py](transformer.py), [pretrained/](pretrained/) | Preserved upstream model and ONNX checkpoints |
| Checkpoint-compatible teacher | [src/fhe_xinet/teacher.py](src/fhe_xinet/teacher.py) | PyTorch graph matching the public checkpoints |
| Student and building blocks | [src/fhe_xinet/](src/fhe_xinet/) | Models, activations, residual blocks, and inference folding |
| Distillation | [src/fhe_distill/](src/fhe_distill/), [scripts/distill.py](scripts/distill.py) | One training entry point for configuration, training, and evaluation |
| Pipeline tools | [scripts/](scripts/), [src/fhe_tools/](src/fhe_tools/) | Download, conversion, validation, data preparation, inference, and CKKS export |
| CPU CKKS | [ckks/](ckks/README.md) | Naive and optimized OpenFHE C++ executables |
| GPU CKKS | [ckks_fides/](ckks_fides/README.md) | FIDESlib GPU inference and a streamed CPU comparison |
| Optimization ablation | [ablation/](ablation/README.md) | BSGS, delayed rescaling, HerPN folding, and residual gain folding experiments |
| Report illustrations | [figures/](figures/) | Architecture and optimization diagrams |

The CPU and GPU backends evaluate the same student. Here, **naive** means before the custom public-weight encoder and fused multiply-add: it already includes packing, BSGS, rotation reuse, delayed rescaling, and folding. The all-off optimization baseline is implemented separately in `ablation/`.

## Teacher and distilled student

**Teacher: public Spaghetti XiNet checkpoint.**

![Spaghetti XiNet teacher: encoder, five residual blocks, and decoder](figures/figure_34x-8.png)

**Student: c64 encoder-decoder with three residual blocks.**

![FHE-friendly student with average pooling, HerPN, nearest upsampling, and skip connections](figures/figure_44x-8.png)

The student uses 16/32/64 channels, 13 convolutions, six quadratic activations, two average-pooling stages, nearest-neighbor upsampling, and two encoder-to-decoder skip connections. Its output head is linear. It has 258,083 trainable parameters and 258,403 exported inference coefficients, compared with 872,016 coefficients in the public Spaghetti teacher. Convolution MACs at 128 × 128 are 320,339,968 for the student and 1,052,983,296 for the teacher; these are plaintext operation counts, not CKKS costs.

![Knowledge distillation from teacher predictions to the student](figures/figure_24x-8.png)

Training uses teacher outputs as targets. The selected recipe uses 1,800 training faces, 200 reserved calibration faces, and 200 validation faces; AdamW, batch size 8, learning rate 0.001, and seed 11. The loss is normalized-pixel MSE + 0.25 L1, with activation range and peak penalties of weight 0.01 each. There are no perceptual/Gram/edge loss terms in this baseline.

HerPN uses degree-two **Hermite** bases and per-basis normalization. Once BN statistics are fixed, each activation is folded into a channelwise `a*x^2 + b*x + c`. Residual gains are absorbed into the second convolution's weights and bias. These are algebraic inference transformations; folding does not fit a new approximation to the trained HerPN function.

## Install and run the teacher

Run commands from the repository root. Use a Python 3.10 virtual environment for the pinned Python dependencies. The C++ backends require Linux or WSL; Python preprocessing and inference also work on Windows.

```bash
python -m pip install -e ".[distill,dev]"
python scripts/download_assets.py --style spaghetti
python scripts/convert_checkpoint.py --style spaghetti
python scripts/validate_checkpoint.py --style spaghetti
python scripts/infer.py --checkpoint models/spaghetti/xinet_pytorch.pt --image assets/astronaut.png --output artifacts/teacher_example.png
```

The asset command verifies/downloads the public Spaghetti ONNX file and an example image. Conversion writes `models/spaghetti/xinet_pytorch.pt`. The data-cache builder generates Spaghetti targets only, in both `mapped` and `pilot` formats; no Picasso teacher checkpoint is required.

The parity validator uses real and synthetic 128 × 128 inputs. Spaghetti has a known synthetic-gradient case that exceeds the ONNX/PyTorch tolerance, so validation can return exit code 1; inspect the per-input report rather than assuming universal parity.

## Distill the selected student

The optional CelebA helper downloads verified source files and selects 2,000 train / 200 validation / 200 test images. The cache builder splits those 2,000 training images into 1,800 training and 200 calibration examples. The dataset and caches are not included in Git. Reuse an existing prepared dataset instead of rerunning the split command on the same output directory. Existing mixed-style caches can reuse their verified Spaghetti data without Picasso weights; their files and manifests are left unchanged. A mapped cache without Spaghetti targets requires a new cache directory.

```bash
python scripts/prepare_celeba.py --output assets/celeba_2400
python scripts/prepare_data.py --data assets/celeba_2400 --cache assets/activation_pairs_1800_v1 --count 1800
python scripts/distill.py --config configs/student_herpn.json --style spaghetti --dry-run
python scripts/distill.py --config configs/student_herpn.json --style spaghetti
```

For a custom dataset, supply a directory containing disjoint `train/` and `val/` folders to `prepare_data.py`; the training folder must contain more than 1,800 images to leave a nonempty calibration split. The teacher and student do not need to have been trained on the same original dataset.

[student_herpn.json](configs/student_herpn.json) defaults to Spaghetti on CPU, as does the optional [curriculum configuration](configs/student_relu_herpn.json). Add `--device cuda` with a compatible CUDA-enabled PyTorch installation to train on GPU. Use `--output models/my_run` for a separate run, or `--resume` with the same configuration to resume an existing compatible checkpoint.

The default output folder is:

```text
models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/
  last.pt    # Training state, including BN statistics; required for folding ablation
  final.pt   # Folded polynomial student for plaintext and CKKS inference
```

All examples use `models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/` for the Spaghetti 3k checkpoints: `final.pt` for inference and the matching `last.pt` for ablation. The preserved measured checkpoints are available locally in this directory. The alternate curriculum configuration and legacy checkpoint loaders remain available for compatibility; they are not the source of the reported results.

## Run the student and export for CKKS

```bash
python scripts/infer.py --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt --image assets/astronaut.png --output artifacts/student_example.png
python scripts/export_ckks.py --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt --images assets/astronaut.png --output artifacts/ckks_payload
```

Preprocessing applies EXIF orientation and a center fit to 128 × 128 with bilinear resampling. The teacher receives BGR pixels in 0–255; the student receives BGR normalized as `pixel / 127.5 - 1`. Only saved display images are clipped. Numerical comparisons use raw outputs.

The export contains `weights.bin`, one sample `.bin` per input, PyTorch FP32/FP64 reference outputs, and a manifest. These are ordinary FP64 tensors, **not an encoded CKKS plaintext cache**. Input filenames must have unique stems. Use a new export directory for each run.

The encrypted graph is fixed to 128 × 128, c64, three residual blocks, and quadratic activations. The exporter rejects teachers, ReLU students, and incompatible student architectures.

### CPU: OpenFHE

With OpenFHE 1.5.0 installed in Linux/WSL:

```bash
cmake -S ckks -B ckks/build -DCMAKE_BUILD_TYPE=Release
cmake --build ckks/build -j 2
export OMP_NUM_THREADS=2
ckks/build/xinet_ckks_naive encrypted artifacts/ckks_payload/weights.bin artifacts/ckks_naive_run artifacts/ckks_payload/astronaut.bin
ckks/build/xinet_ckks encrypted artifacts/ckks_payload/weights.bin artifacts/ckks_optimized_run artifacts/ckks_payload/astronaut.bin
```

See [CPU instructions](ckks/README.md) for dependency settings, packing checks, optimizations, and result fields. Both executables require new output directories.

### GPU: FIDESlib

The GPU path uses FIDESlib 2.2.0, its patched OpenFHE 1.6.1, and CUDA 12.8. From Linux/WSL:

```bash
python3 ckks_fides/build.py --prepare-env
export OMP_NUM_THREADS=2
~/fhe-xinet-fides-v1/app-gpu/xinet_streamed run artifacts/ckks_payload/weights.bin artifacts/fides_run artifacts/ckks_payload/astronaut.bin --tile=8
```

The setup helper requires Python 3.12, an existing CPU OpenFHE 1.5.0 installation, and a suitable NVIDIA environment. It is pinned to RTX 3060 / SM86. See [GPU instructions](ckks_fides/README.md) before building on another GPU.

## Recorded results

These are preserved Spaghetti 3k measurements, not benchmarks rerun on each checkout. The machine used an Intel Core i7-12700F, 32 GiB RAM, two CPU threads, and an RTX 3060 with 12 GB VRAM. CKKS used ring dimension 65,536, 32,768 slots, depth budget 30, and a 40-bit scale. The graph finishes at level 29 with two output ciphertexts.

### Distillation fidelity

On 200 held-out faces, comparing **student output directly with teacher output**:

| Metric | Student |
|---|---:|
| Median SSIM ↑ | 0.7538733 |
| Median PSNR ↑ | 27.67726 dB |
| Mean normalized MSE ↓ | 0.006963508 |

These measure teacher-output reproduction, not input preservation or an absolute measure of artistic quality. Plaintext student forward latency was 5.9744 ms on CPU and 0.9555 ms on GPU (medians; FP32, batch 1, resident inputs/weights, no I/O or transfers).

### Encrypted inference

Two fixed 128 × 128 faces (`166936`, `168943`); times below are means across the two inputs. Memory and raw FP32-reference errors are maxima across the inputs.

| CPU encoder/FMA experiment | Server time including streamed encoding | Peak host RSS | Max error, pixel units |
|---|---:|---:|---:|
| Naive CPU | 565.905 s | 6.333 GiB | 0.005284 |
| Optimized CPU | 334.674 s | 6.333 GiB | 0.011677 |

The optimized implementation was **1.69× faster** in this preserved comparison. It reused a historical baseline and independent keys; it is not a repeated statistical study.

| Separate streamed CPU/GPU experiment | Preparation-excluded segments | Actual server wall time | Peak host RSS | Max error, pixel units |
|---|---:|---:|---:|---:|
| OpenFHE CPU adapter | 169.304 s | 308.458 s | 6.337 GiB | 0.008554 |
| FIDESlib GPU adapter | 120.532 s | 281.050 s | 6.930 GiB | 0.019112 |

The GPU path was **1.405× faster** for preparation-excluded segments and **1.098× faster** for actual server wall time. Device-wide GPU memory reached 11.802 GiB. CPU/GPU library versions and primitives differ, so this compares complete implementation paths. One run per input/backend was recorded.

Preparation is performed in small streamed batches and subtracted from the online segments; no full encoded-weight cache is materialized. Transfers, allocation, and synchronization remain included. These segments are not measured latency for a service with resident pre-encoded weights. The two tables use different benchmark paths and runs and should not be combined into one speedup chain. Context/key setup and client encryption/decryption are recorded separately from server time.

The [ablation results](ablation/README.md) additionally separate BSGS, delayed rescaling, HerPN folding, and residual gain folding. Full-model delayed rescaling improved preparation-excluded median time by 2.187×; other effects depend on the layer and modulus-chain settings.

## Data and result availability

The public ONNX checkpoints are tracked under `pretrained/`. Student checkpoints (`models/`), datasets (`data/`), caches (`assets/`), and raw experiments (`artifacts*/`) are excluded from Git. Train a student using the commands above or supply an existing compatible checkpoint. The figures are included under `figures/`.
