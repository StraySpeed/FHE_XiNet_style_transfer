"""Protocol and provenance shared by the ablation-only tools."""
import hashlib
import itertools
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FACTORS = ("bsgs", "delay", "herpn_fold", "gain_fold")


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def new_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def parse_arm(name):
    if not re.fullmatch(r"B[01]D[01]H[01]G[01]", name):
        raise ValueError(f"Invalid arm {name}; expected B0D0H0G0")
    return dict(zip(FACTORS, map(int, name[1::2])))


def arms(names=None):
    if names:
        for name in names:
            parse_arm(name)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate arms")
        return list(names)
    return ["B%dD%dH%dG%d" % bits for bits in itertools.product((0, 1), repeat=4)]


def required_level(herpn_fold, gain_fold):
    return 17 + 6 * (2 if herpn_fold else 5) + (0 if gain_fold else 3)


def source_hashes():
    files = [ROOT / "transformer.py"]
    for base in ("src/fhe_xinet", "ckks", "ckks_fides", "ablation"):
        files.extend(p for p in (ROOT / base).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".h", ".cpp", ".json", ".txt")
                     and "build" not in p.relative_to(ROOT / base).parts)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(files))}
