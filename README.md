# FHE XiNet Style Transfer

XiNet 교사를 이용해 128×128 화풍 변환 학생 모델을 증류하고, 학생의 전체 연산을 RNS-CKKS로 실행하는 프로젝트입니다. Picasso muse와 Spaghetti를 지원합니다.

저자 저장소 [AlbertoAncilotto/XiNet_style_transfer](https://github.com/AlbertoAncilotto/XiNet_style_transfer)의 이력을 유지합니다. 원본 `transformer.py`와 `pretrained/*.onnx`는 보존하며, 체크포인트 호환 구현과 학생 모델은 별도로 관리합니다. 원본 기준 커밋은 `486a9b72dccb280dce9b06170e6d86f9ada4f375`입니다.

## 공개 코드 구성

| 구성 | 위치 | 역할 |
|---|---|---|
| 원본 XiNet | [transformer.py](transformer.py), [pretrained/](pretrained/) | 저자 모델 파일과 공개 ONNX 가중치 |
| 교사 호환 모델 | [src/fhe_xinet/teacher.py](src/fhe_xinet/teacher.py) | 두 공개 체크포인트의 실제 구조를 재현하는 PyTorch 모델 |
| FHE 학생 | [src/fhe_xinet/student.py](src/fhe_xinet/student.py) | c64 인코더·디코더, 잔차 블록 3개, 2차 활성화 6개 |
| 공통 빌딩 블록 | [src/fhe_xinet/](src/fhe_xinet/) | 활성화·잔차 블록·추론용 계수 합치기; 학습 코드는 포함하지 않음 |
| 증류 파이프라인 | [src/fhe_distill/](src/fhe_distill/), [scripts/distill.py](scripts/distill.py) | 데이터·손실·학습·평가·체크포인트; 학습 진입점 하나 |
| 변환 도구 | [src/fhe_tools/](src/fhe_tools/) | 교사 ONNX 이식·검증, 데이터 준비, CKKS 내보내기 |
| CKKS Naive | [ckks/naive.cpp](ckks/naive.cpp), [ckks/encrypted.h](ckks/encrypted.h) | 표준 OpenFHE 인코딩과 곱셈·덧셈으로 실행하는 기준선 |
| CKKS Optimized | [ckks/main.cpp](ckks/main.cpp), [ckks/optimized.h](ckks/optimized.h) | 공개 가중치 인코딩과 곱셈·누적 최적화 |
| Optimized GPU 옵션 | [ckks_fides/](ckks_fides/) | 같은 학생·그래프의 FIDESlib GPU 실행 및 가중치 준비 시간 분리 |

CKKS 두 버전은 모델·그래프·패킹·암호 파라미터를 공유합니다. 여기서 Naive는 **커스텀 인코더와 fused multiply-add를 적용하기 전 기준선**입니다. 이 기준선에도 SIMD 패킹, BSGS, 회전 사전 계산은 포함되어 있습니다. GPU 옵션은 별도 학생 모델이 아닙니다.

`legacy_student.py`와 관련 로더는 이전 체크포인트 호환을 위해 유지합니다. 기본 공개 실행 경로는 `student.py`의 c64 모델입니다.

## 설치

Python 3.10 가상환경에서 프로젝트 루트를 기준으로 실행합니다.

```bash
python -m pip install -e ".[distill,dev]"
python scripts/download_assets.py --style all
python scripts/convert_checkpoint.py --style all
```

원본 교사 변환 결과는 `models/picasso/xinet_pytorch.pt`, `models/spaghetti/xinet_pytorch.pt`에 저장됩니다. CPU가 기본값이며, CUDA 학습은 해당 환경에 CUDA 지원 PyTorch를 설치한 뒤 `--device cuda`를 지정합니다. 원본 저자 학습 환경은 `requirements.txt`, 이 프로젝트 환경은 `requirements-fhe.txt`입니다.

## 교사 변환 검증과 이미지 실행

```bash
python scripts/validate_checkpoint.py --style all
python scripts/infer.py --checkpoint models/spaghetti/xinet_pytorch.pt --image assets/astronaut.png --output artifacts/teacher_example.png
```

검증은 128×128의 실제·합성 입력을 사용합니다. 공개 Spaghetti 체크포인트는 기존 합성 그라데이션 입력에서 허용 오차를 넘는 알려진 사례가 있어 전체 검증이 종료 코드 1을 반환할 수 있습니다. 검증 기준을 완화하지 않고 입력별 결과를 기록합니다.

`infer.py`는 교사와 내보낸 학생 `final.pt`를 모두 지원합니다. 입력은 EXIF 방향 적용 후 중앙 기준 128×128 bilinear 리사이즈이며, PNG 저장 시에만 출력 범위를 제한합니다.

## 학생 증류: 하나의 진입점

[configs/](configs/)에는 실행용 설정 두 개만 있습니다. 두 설정 모두 CPU를 기본으로 Picasso·Spaghetti를 학습합니다.

| 설정 | 일정 | 목적 |
|---|---|---|
| [student_herpn.json](configs/student_herpn.json) | HerPN 3,000 step, 1,000 step 이후 BN 고정 | 기존 CKKS 기준선 재현 |
| [student_relu_herpn.json](configs/student_relu_herpn.json) | ReLU 3,000 → 전환 1,000 → HerPN 500 → BN 고정 1,500 | A1 윤곽 손실을 적용한 최신 품질 후보 재현 |

`data/images/train`, `data/images/val`에 겹치지 않는 이미지를 준비합니다. 기본 캐시는 학습 1,800장을 사용하므로 train에는 보정용으로 남길 이미지를 포함해 1,800장보다 많은 이미지가 필요합니다. CelebA 다운로드·분할 도구의 선택 사항은 `python scripts/prepare_celeba.py --help`에서 확인합니다. 데이터셋은 저장소에 포함하지 않습니다.

```bash
python scripts/prepare_data.py --data data/images --cache assets/activation_pairs_1800_v1 --count 1800
python scripts/distill.py --config configs/student_herpn.json --dry-run
python scripts/distill.py --config configs/student_herpn.json --style spaghetti
# 최신 후보: 필요한 경우 --device cuda 추가
python scripts/distill.py --config configs/student_relu_herpn.json --style spaghetti
```

출력 체크포인트:

- 기준선: `models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt`
- 최신 후보: `models/student_relu_herpn/spaghetti/c64/aespa_herpn_freeze4500/final.pt`

`final.pt`는 BN과 잔차 gain을 합친 추론용 체크포인트입니다. 학습 재개에는 `last.pt`와 같은 설정의 `--resume`을 사용합니다. 기존 결과를 덮어쓰지 않으려면 새 `--output`을 지정합니다.

기존 최신 Spaghetti 후보는 얼굴 200장에서 기준선보다 재현도가 좋았지만, 블록 체크무늬에서 큰 출력과 CKKS 오차가 관측되었습니다. 최신 후보를 모든 입력에 안정적인 모델로 취급하지 않습니다. 두 설정 모두 입력 분포에 따른 수치 검증이 필요합니다.

## 평문 학생 → CKKS

```bash
python scripts/infer.py --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt --image assets/astronaut.png --output artifacts/student_example.png
python scripts/export_ckks.py --checkpoint models/student_herpn/spaghetti/c64/aespa_herpn_freeze1000/final.pt --images assets/astronaut.png --output artifacts/ckks_payload
```

`export_ckks.py`는 임의의 입력 이미지와 기존/신규 **c64·잔차 블록 3개·2차 활성화 학생**을 받습니다. 교사, ReLU 학생, 다른 폭이나 블록 수는 현재 C++ 그래프와 맞지 않으므로 거부합니다. 출력은 작은 FP64 텐서 파일과 PyTorch FP32/FP64 기준값이며, 대형 CKKS 인코딩 가중치 캐시를 만들지 않습니다.

Linux/WSL의 OpenFHE 1.5.0 환경에서:

```bash
cmake -S ckks -B ckks/build -DCMAKE_BUILD_TYPE=Release
cmake --build ckks/build -j 2
export OMP_NUM_THREADS=2
# 두 명령은 같은 weights.bin과 입력을 사용하며 각각 새 출력 폴더가 필요합니다.
ckks/build/xinet_ckks_naive encrypted artifacts/ckks_payload/weights.bin artifacts/ckks_naive_run artifacts/ckks_payload/astronaut.bin
ckks/build/xinet_ckks encrypted artifacts/ckks_payload/weights.bin artifacts/ckks_optimized_run artifacts/ckks_payload/astronaut.bin
```

빌드 조건, 평문·패킹 검증 및 결과 파일은 [CKKS 실행 안내](ckks/README.md), GPU 설치와 실행은 [FIDESlib 실행 안내](ckks_fides/README.md)를 참고합니다. CKKS 백엔드는 현재 128×128 c64 그래프에 고정되어 있습니다.

## 검증 및 파일 보존

```bash
# download_assets와 convert_checkpoint를 먼저 실행합니다.
python -m pytest tests -q
```

`scripts/`에는 다운로드, 변환, 변환 검증, 데이터 준비, 증류, 추론, CKKS 내보내기만 남깁니다. 개선 실험의 조합 실행·비교·보고서 생성 스크립트와 실험 전용 설정은 공개 실행 경로에서 제거했습니다.

원본 ONNX 가중치는 포함되어 있습니다. 증류한 학생 체크포인트 `models/`, 개인 데이터 `data/`, 캐시 `assets/`, 측정 결과·보관 코드 `artifacts*/`, 기존 연구 노트 `docs/`는 로컬에 보존하고 Git에서 제외합니다. **학생 가중치는 현재 별도 배포하지 않으며**, 위 설정으로 학습하거나 기존 로컬 `final.pt`를 지정해야 합니다. 실행 코드와 테스트는 Git에 포함할 수 있습니다.

## 저자 원본 안내

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1EFQ5R8FS5KrzOagKNiRBDcJhj1elPOz2?usp=sharing)


This project provides a **PyTorch-based implementation** for training neural style transfer models using the **XiNet architecture**. The main training workflow is contained in `train_notebook.ipynb`, which demonstrates how to set up the dataset, configure training parameters, load models, compute losses, and run the training loop.

## Key Features
- Multiple style image options (see `images/` directory)
- Configurable training parameters for different styles
- Uses VGG, CLIP, and custom Transformer networks

## Usage
1. Install dependencies from `requirements.txt`.
2. Place your style images in the `images/` directory.
3. Adjust configuration cells in the notebook as needed.
4. Run `train_notebook.ipynb` to start training.

## Requirements
- Python 3.8+
- PyTorch
- torchvision
- tqdm
- numpy
- COCO2017 dataset (or your own image dataset)

> For more details, see comments in the notebook cells.
