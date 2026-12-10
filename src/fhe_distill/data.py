"""Image preprocessing, deterministic batches and verified Spaghetti cache generation."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from filelock import FileLock
from fhe_tools.assets import MODELS, sha256
from fhe_tools.conversion import load_checkpoint
from .checkpoints import save, json_save

CACHE_FORMAT = "native-fixed-teacher-pairs-v1"
FORMAT = "native-activation-control-v1"
CACHE_STYLES = ("spaghetti",)


def image_tensor(path):
    with Image.open(path) as image:
        rgb = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (128, 128),
                           method=Image.Resampling.BILINEAR)
        bgr = np.asarray(rgb)[:, :, ::-1].transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(bgr, dtype=np.float32))


class Images(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        self.paths = sorted(p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
        if not self.paths:
            raise ValueError(f"No training/validation images in {self.root}")
        self.hashes = [sha256(p) for p in self.paths]
        manifest = "\n".join(f"{p.relative_to(self.root).as_posix()} {h}" for p, h in zip(self.paths, self.hashes))
        self.fingerprint = hashlib.sha256(manifest.encode()).hexdigest()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return image_tensor(self.paths[i])


def training_batches(dataset, batch_size, seed, start, stop):
    """Shuffle once per epoch; a resumed step sees the same next batch."""
    per_epoch = (len(dataset) + batch_size - 1) // batch_size
    for epoch in range(start // per_epoch, (stop + per_epoch - 1) // per_epoch):
        rng = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(len(dataset), generator=rng).tolist()
        flips = torch.rand(len(order), generator=rng) < 0.5
        for batch in range(per_epoch):
            step = epoch * per_epoch + batch
            if start <= step < stop:
                tensors = []
                for pos in range(batch * batch_size, min((batch + 1) * batch_size, len(order))):
                    x = dataset[order[pos]]
                    tensors.append(x.flip((-1,)) if flips[pos] else x)
                yield step, torch.stack(tensors)


class MappedImages:
    """Read only one requested batch; never materialize the full image cache."""
    def __init__(self, path, indices=None):
        self.array = np.load(path, mmap_mode="r", allow_pickle=False)
        self.indices = np.arange(len(self.array)) if indices is None else np.asarray(indices)
        if self.array.dtype != np.float32 or self.array.shape[1:] != (3, 128, 128):
            raise ValueError(f"Invalid cache tensor: {path}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, torch.Tensor):
            index = index.numpy()
        return torch.from_numpy(np.array(self.array[self.indices[index]], copy=True))


def batches(count, batch_size, seed, start, stop):
    per_epoch = (count+batch_size-1)//batch_size
    for epoch in range(start//per_epoch, (stop+per_epoch-1)//per_epoch):
        order = torch.randperm(count, generator=torch.Generator().manual_seed(seed+epoch))
        for offset in range(0, count, batch_size):
            step = epoch*per_epoch+offset//batch_size
            if start <= step < stop:
                yield step, order[offset:offset+batch_size]


@torch.inference_mode()
def prepare_pilot(data, cache, count=128, seed=11, batch_size=8):
    train, val = Images(data / "train"), Images(data / "val")
    if not 1 <= count <= len(train):
        raise ValueError("Invalid training subset size")
    if set(train.hashes).intersection(val.hashes):
        raise ValueError("Identical file content in train and val")
    selected = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:count].tolist()
    datasets = {"train": Subset(train, selected), "val": val}
    metadata = {"format": CACHE_FORMAT, "count": count, "selection_seed": seed,
                "preprocessing": "EXIF RGB, centered bilinear 128x128, BGR /127.5 -1; no augmentation",
                "train_source_sha256": train.fingerprint, "val_source_sha256": val.fingerprint,
                "filenames": {"train": [train.paths[i].name for i in selected], "val": [p.name for p in val.paths]},
                "file_sha256": {"train": [train.hashes[i] for i in selected], "val": val.hashes}}
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / ".lock"), timeout=0):
        manifest_path = cache / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"dataset": metadata, "styles": {}}
        if manifest["dataset"] != metadata:
            raise ValueError("Cache dataset/selection differs; choose another --cache")
        for style in CACHE_STYLES:
            spec = MODELS[style]
            path = cache / f"{style}.pt"
            teacher_hash = sha256(spec.checkpoint_path)
            if style in manifest["styles"]:
                entry = manifest["styles"][style]
                if entry["teacher_sha256"] != teacher_hash or entry["cache_sha256"] != sha256(path):
                    raise ValueError(f"Cache or teacher changed: {style}")
                continue
            if path.exists():
                raise FileExistsError(f"Unregistered cache file: {path}")
            teacher, info = load_checkpoint(spec.checkpoint_path)
            if (info["style"], info["source_sha256"]) != (style, spec.sha256):
                raise ValueError("Teacher provenance mismatch")
            teacher.eval().requires_grad_(False)
            pairs = {}
            for split, dataset in datasets.items():
                inputs, targets = [], []
                for x in DataLoader(dataset, batch_size=batch_size):
                    y = teacher(x)
                    if not torch.isfinite(y).all():
                        raise FloatingPointError("Nonfinite teacher target")
                    inputs.append(x/127.5-1)
                    targets.append(y/127.5-1)
                pairs[split] = {"inputs": torch.cat(inputs), "targets": torch.cat(targets)}
            if sha256(spec.checkpoint_path) != teacher_hash:
                raise ValueError("Teacher changed while preparing cache")
            save({"format": CACHE_FORMAT, "dataset": metadata, "style": style,
                  "teacher_sha256": teacher_hash, "pairs": pairs}, path)
            manifest["styles"][style] = {"teacher_sha256": teacher_hash, "cache_sha256": sha256(path)}
            json_save(manifest, manifest_path)
            print(f"Prepared {style}: {count} train / {len(val)} validation pairs", flush=True)
    return manifest


def load_pairs(cache, style):
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["styles"][style]
    path = cache / f"{style}.pt"
    if entry["cache_sha256"] != sha256(path):
        raise ValueError("Teacher-pair cache checksum mismatch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state.get("format") != CACHE_FORMAT or state.get("dataset") != manifest["dataset"]
            or state.get("style") != style or state.get("teacher_sha256") != entry["teacher_sha256"]):
        raise ValueError("Teacher-pair metadata mismatch")
    if sha256(MODELS[style].checkpoint_path) != entry["teacher_sha256"]:
        raise ValueError("Teacher checkpoint changed")
    for split, pair in state["pairs"].items():
        expected = (len(state["dataset"]["filenames"][split]), 3, 128, 128)
        for value in pair.values():
            if value.shape != expected or value.dtype != torch.float32 or not torch.isfinite(value).all() or value.abs().max() > 1.00001:
                raise ValueError(f"Invalid cached {split} tensor")
    return state, entry["cache_sha256"]


@torch.inference_mode()
def prepare(data, cache, seed=11, train_count=1800, batch_size=4):
    train, val = Images(data/"train"), Images(data/"val")
    if not 128 <= train_count < len(train):
        raise ValueError("Reserve a nonempty calibration set and at least 128 training images")
    if set(train.hashes).intersection(val.hashes):
        raise ValueError("Train/validation overlap")
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed)).tolist()
    splits = {"train": (train, order[:train_count]), "calibration": (train, order[train_count:]),
              "val": (val, list(range(len(val))))}
    dataset = {"selection_seed": seed, "train_source_sha256": train.fingerprint,
               "val_source_sha256": val.fingerprint,
               "preprocessing": "EXIF RGB center-fit bilinear 128x128; BGR /127.5 -1; no augmentation",
               "splits": {s: {"filenames": [d.paths[i].name for i in ids],
                              "file_sha256": [d.hashes[i] for i in ids]} for s,(d,ids) in splits.items()}}
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache/".lock"), timeout=0):
        manifest_path = cache/"manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["dataset"] != dataset:
                raise ValueError("Cache dataset changed")
            # Reuse only the requested style. Legacy mixed caches remain intact
            # and do not require unrelated Picasso files or teacher weights.
            for style in CACHE_STYLES:
                if style not in manifest.get("teachers", {}):
                    raise ValueError(f"Cache has no {style} targets; use a fresh destination")
                load_data(cache, style)
            return manifest
        if any(p.name != ".lock" for p in cache.iterdir()):
            raise FileExistsError("Incomplete cache; use a fresh destination")
        manifest = {"format": FORMAT, "dataset": dataset, "device": "cpu", "files": {}, "teachers": {}}
        for style in CACHE_STYLES:
            spec = MODELS[style]
            teacher_hash = sha256(spec.checkpoint_path)
            teacher, info = load_checkpoint(spec.checkpoint_path)
            if (info["style"], info["source_sha256"]) != (style, spec.sha256):
                raise ValueError("Teacher provenance mismatch")
            teacher.eval().requires_grad_(False).cpu()
            for split, (dataset_obj, indices) in splits.items():
                xname, yname = f"{split}_inputs.npy", f"{style}_{split}_targets.npy"
                shape = (len(indices), 3, 128, 128)
                xs = None if xname in manifest["files"] else np.lib.format.open_memmap(cache/xname, mode="w+", dtype="float32", shape=shape)
                ys = np.lib.format.open_memmap(cache/yname, mode="w+", dtype="float32", shape=shape)
                for offset in range(0, len(indices), batch_size):
                    x = torch.stack([dataset_obj[i] for i in indices[offset:offset+batch_size]])
                    y = teacher(x)/127.5-1
                    if not torch.isfinite(y).all() or y.abs().max() > 1.00001:
                        raise FloatingPointError("Invalid teacher output")
                    if xs is not None:
                        xs[offset:offset+len(x)] = (x/127.5-1).numpy()
                    ys[offset:offset+len(x)] = y.numpy()
                    if offset % 100 == 0:
                        ys.flush()
                        if xs is not None:
                            xs.flush()
                        print(f"PREP {style} {split} {offset}/{len(indices)}", flush=True)
                ys.flush()
                del ys
                if xs is not None:
                    xs.flush()
                    del xs
                    manifest["files"][xname] = sha256(cache/xname)
                manifest["files"][yname] = sha256(cache/yname)
            if sha256(spec.checkpoint_path) != teacher_hash:
                raise ValueError("Teacher changed during cache preparation")
            manifest["teachers"][style] = teacher_hash
            del teacher
        json_save(manifest, manifest_path)
        return manifest


def load_data(cache, style):
    manifest = json.loads((cache/"manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != FORMAT or sha256(MODELS[style].checkpoint_path) != manifest["teachers"][style]:
        raise ValueError("Cache or teacher provenance mismatch")
    result = {}
    for split, info in manifest["dataset"]["splits"].items():
        pair = {}
        for key, filename in (("inputs", f"{split}_inputs.npy"), ("targets", f"{style}_{split}_targets.npy")):
            if sha256(cache/filename) != manifest["files"][filename]:
                raise ValueError(f"Cache checksum mismatch: {filename}")
            pair[key] = MappedImages(cache/filename)
            if len(pair[key]) != len(info["filenames"]):
                raise ValueError("Wrong image count")
        result[split] = pair
    return result, manifest


def load_training_pairs(cache, style):
    cache = Path(cache)
    manifest = json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
    if 'styles' in manifest:
        state, _ = load_pairs(cache, style)
        manifest = dict(manifest, teachers={s: v['teacher_sha256'] for s, v in manifest['styles'].items()},
                        dataset=dict(manifest['dataset'], splits={s: {'filenames': names}
                                     for s, names in state['dataset']['filenames'].items()}))
        return state['pairs'], manifest
    return load_data(cache, style)
