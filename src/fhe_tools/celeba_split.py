"""Build the shared 2,000/200/200 CelebA experiment from verified original files."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from .assets import sha256


# Original archive/annotations and digests published by torchvision.datasets.CelebA.
CHECKSUMS = {
    "img_align_celeba.zip": "00d2c5bc6d35e252742224ab0c1e8fcb",
    "identity_CelebA.txt": "32bd1bd63d3c78cd57e08160ec5ed1e2",
    "list_eval_partition.txt": "d32c9cbf5e040fd4025c592c306e6668",
}
MIRROR = "https://huggingface.co/datasets/Yuehao/celeba/resolve/35ebb31405e9da028409199a494f2e77eb10f253/"
SPLITS = (("train", 2000), ("val", 200), ("test", 200))


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_sources(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in CHECKSUMS.items():
        path = raw / name
        if path.is_file():
            if md5(path) != expected:
                raise ValueError(f"Existing file checksum mismatch: {path}")
            continue
        with TemporaryDirectory(dir=raw) as staging:
            new = Path(staging) / name
            with urlopen(MIRROR + name, timeout=120) as response, new.open("wb") as out:
                copyfileobj(response, out, 1024 * 1024)
            if md5(new) != expected:
                raise ValueError(f"Download checksum mismatch: {name}")
            new.replace(path)


def build(raw, output, seed):
    if output.exists():
        raise FileExistsError(f"Choose an unused output directory: {output}")
    prepare_sources(raw)
    identities = dict(line.split() for line in (raw / "identity_CelebA.txt").read_text().splitlines())
    partitions = dict(line.split() for line in (raw / "list_eval_partition.txt").read_text().splitlines())
    if identities.keys() != partitions.keys() or len(identities) != 202599:
        raise ValueError("Incomplete or inconsistent CelebA metadata")
    by_id, groups = defaultdict(list), defaultdict(set)
    for name, person in identities.items():
        by_id[person].append(name)
        groups[person].add(partitions[name])

    def rank(value):
        return hashlib.sha256(f"{seed}|{value}".encode("ascii")).digest()

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".celeba-") as staging:
        root = Path(staging) / "split"
        root.mkdir()
        rows, used_hashes = [], set()
        with ZipFile(raw / "img_align_celeba.zip") as archive:
            for partition, (split, limit) in enumerate(SPLITS):
                folder = root / split
                folder.mkdir()
                people = sorted((p for p in by_id if groups[p] == {str(partition)}), key=rank)
                count = 0
                for person in people:
                    for name in sorted(by_id[person], key=rank):
                        data = archive.read(f"img_align_celeba/{name}")
                        digest = hashlib.sha256(data).hexdigest()
                        if digest in used_hashes:
                            continue
                        (folder / name).write_bytes(data)
                        rows.append((split, name, person, partition, digest))
                        used_hashes.add(digest)
                        count += 1
                        break
                    if count == limit:
                        break
                if count != limit:
                    raise ValueError(f"Insufficient distinct identities for {split}")
        if len({row[2] for row in rows}) != len(rows):
            raise ValueError("Identity occurs more than once")
        with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("split", "filename", "identity_id", "official_partition", "image_sha256"))
            writer.writerows(rows)
        report = {
            "dataset": "CelebA aligned JPEG", "seed": seed, "counts": dict(SPLITS),
            "unique_identities": len({row[2] for row in rows}), "unique_file_hashes": len(used_hashes),
            "selection": "One image per identity, within its original partition. Rank IDs/files by SHA256(seed|value).",
            "manifest_sha256": sha256(root / "manifest.csv"), "source_md5": CHECKSUMS,
            "dataset_home": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html", "mirror_base": MIRROR,
        }
        (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        root.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("assets/celeba_raw"))
    parser.add_argument("--output", type=Path, default=Path("assets/celeba_2400"))
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    result = build(args.raw, args.output, args.seed)
    print(f"{args.output}: {result['counts']} (manifest SHA256 {result['manifest_sha256']})")


if __name__ == "__main__":
    main()
