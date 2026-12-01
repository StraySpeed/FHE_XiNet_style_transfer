"""Download pinned public assets, or verify an existing local copy."""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
from urllib.request import urlopen

SOURCE_COMMIT = "486a9b72dccb280dce9b06170e6d86f9ada4f375"

@dataclass(frozen=True)
class ModelSpec:
    style: str
    filename: str
    sha256: str

    @property
    def url(self) -> str:
        return ("https://raw.githubusercontent.com/AlbertoAncilotto/XiNet_style_transfer/"
                f"{SOURCE_COMMIT}/pretrained/{self.filename}")

    @property
    def onnx_path(self) -> Path:
        return Path("pretrained") / self.filename

    @property
    def checkpoint_path(self) -> Path:
        return Path("models") / self.style / "xinet_pytorch.pt"

    @property
    def artifact_dir(self) -> Path:
        return Path("artifacts") / self.style


MODELS = {
    "picasso": ModelSpec("picasso", "muse_160a75.onnx",
                         "0f7d7ed535536223062c3b5e09dc017b475b32d486e8d5db655dde624ac493b2"),
    "spaghetti": ModelSpec("spaghetti", "spaghetti_160a75.onnx",
                           "49542628feea583a0cde82e80351e13ce41ec9af1625375c39b277a101124d1c"),
}
IMAGE_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/astronaut.png"
IMAGE_SHA256 = "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"
DEFAULT_IMAGE = Path("assets/astronaut.png")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def identify_model(path: str | Path) -> ModelSpec:
    actual = sha256(path)
    for spec in MODELS.values():
        if actual == spec.sha256:
            return spec
    raise ValueError(f"SHA256 mismatch: {path} is not a supported public Picasso/Spaghetti checkpoint")


def fetch_verified(path: Path, url: str, expected: str) -> Path:
    if path.exists():
        verify_sha256(path, expected)
        return path
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Downloaded content has an unexpected SHA256: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args()
    selected = MODELS.values() if args.style == "all" else [MODELS[args.style]]
    downloads = [(s.onnx_path, s.url, s.sha256) for s in selected]
    for path, url, digest in downloads + [(args.image, IMAGE_URL, IMAGE_SHA256)]:
        print(f"Verified {fetch_verified(path, url, digest)}: {digest}")


if __name__ == "__main__":
    main()

