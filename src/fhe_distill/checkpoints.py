"""Atomic checkpoint I/O and backwards-compatible inference loaders."""
from contextlib import contextmanager
import json
import os
import tempfile
from pathlib import Path
import torch
from fhe_xinet.student import FHEStyleNet, make_model
from fhe_xinet.legacy_student import StudentXiNet

FORMAT = "fhe-distill-v2"
LEGACY_FORMAT = "xinet-herpn-128-v1"


@contextmanager
def atomic_target(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(payload, path):
    with atomic_target(path) as tmp:
        torch.save(payload, tmp)


def json_save(value, path):
    with atomic_target(path) as temp:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_inference(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    fmt, kind = state.get('format'), state.get('kind')
    cfg = state.get('config', {})
    if fmt is None:
        from fhe_tools.conversion import load_checkpoint
        model, metadata = load_checkpoint(path)
        return model.eval().requires_grad_(False).to(device), metadata
    if fmt == LEGACY_FORMAT and kind == 'folded':
        model = StudentXiNet(cfg['blocks'], folded=True)
        model.load_state_dict(state['student'])
    elif fmt in (FORMAT, 'fhe-style-native-v1', 'native-activation-control-v1', 'c64-aespa-herpn-v1') and kind == 'exported':
        activation = 'relu' if cfg.get('activation') == 'relu' else 'poly'
        model = make_model(activation, width=cfg.get('width', 'c64'),
                           residual_blocks=cfg.get('residual_blocks', 3), exported=True)
        model.load_state_dict(state['model'])
    else:
        raise ValueError('Expected an exported inference checkpoint; training checkpoints require resume')
    return model.eval().requires_grad_(False).to(device), state


def load_legacy(path, device="cpu"):
    model, state = load_inference(path, device)
    if state.get('format') != LEGACY_FORMAT:
        raise ValueError('Expected a legacy student checkpoint')
    return model, state['config']
