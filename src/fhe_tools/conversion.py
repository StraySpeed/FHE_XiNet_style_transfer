"""Copy all public ONNX Conv parameters into a standalone PyTorch model."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn

from .assets import MODELS, SOURCE_COMMIT, identify_model
from fhe_xinet.teacher import ARCHITECTURE, IMPLEMENTATION, XiNet


def load_source(path: str | Path) -> onnx.ModelProto:
    identify_model(path)
    source = onnx.load(str(path))
    onnx.checker.check_model(source)
    return source


def reconstruct(path: str | Path) -> tuple[XiNet, dict]:
    spec = identify_model(path)
    source = load_source(path)
    initializers = {t.name: numpy_helper.to_array(t) for t in source.graph.initializer}
    model = XiNet()
    modules = dict(model.named_modules())
    destinations = model.onnx_module_map()
    mapping = []
    used = set()
    with torch.no_grad():
        for node in source.graph.node:
            if node.op_type != "Conv":
                continue
            module_path = destinations[node.name]
            module = modules[module_path]
            if not isinstance(module, nn.Conv2d):
                raise ValueError(f"Expected Conv2d at {module_path}")
            expected_inputs = 3 if module.bias is not None else 2
            if len(node.input) != expected_inputs:
                raise ValueError(f"Unexpected bias configuration: {node.name}")
            for suffix, tensor_name in zip(("weight", "bias"), node.input[1:]):
                array = initializers[tensor_name]
                target = getattr(module, suffix)
                if array.dtype != np.float32 or tuple(array.shape) != tuple(target.shape):
                    raise ValueError(f"Parameter dtype/shape mismatch: {tensor_name}")
                if not np.isfinite(array).all():
                    raise ValueError(f"Nonfinite parameter: {tensor_name}")
                target.copy_(torch.from_numpy(array.copy()))
                exact = np.array_equal(target.cpu().numpy(), array)
                if not exact:
                    raise ValueError(f"Parameter copy changed values: {tensor_name}")
                used.add(tensor_name)
                mapping.append({"onnx_node": node.name, "onnx_initializer": tensor_name,
                                "torch_parameter": f"{module_path}.{suffix}",
                                "shape": list(array.shape), "exact_copy": exact})
    if used != set(initializers):
        raise ValueError("Some ONNX initializers were not transferred")
    if {item["torch_parameter"] for item in mapping} != set(model.state_dict()):
        raise ValueError("Some PyTorch parameters were not transferred")
    metadata = {
        "architecture": ARCHITECTURE, "style": spec.style, "source_url": spec.url,
        "source_commit": SOURCE_COMMIT, "source_sha256": spec.sha256,
        "implementation": IMPLEMENTATION,
        "source_opset": [{"domain": x.domain, "version": x.version} for x in source.opset_import],
        "source_producer": {"name": source.producer_name, "version": source.producer_version},
        "parameter_tensors": len(mapping),
        "parameter_elements": sum(p.numel() for p in model.parameters()),
        "convolutions": sum(isinstance(m, nn.Conv2d) for m in model.modules()),
        "input": "float32 BGR NCHW [0,255]", "output": "sigmoid(logits)*255, BGR NCHW",
        "normalization": "BN already folded; no BN or InstanceNorm layers added",
        "fhe": False, "mapping": mapping,
    }
    return model.eval(), metadata


def save_checkpoint(model: XiNet, metadata: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Plain tensors + JSON-like metadata, loadable with weights_only=True.
    torch.save({"format_version": 1, "metadata": metadata,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, path)


def load_checkpoint(path: str | Path) -> tuple[XiNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1 or payload["metadata"]["architecture"] != ARCHITECTURE:
        raise ValueError("Unsupported checkpoint format or architecture")
    model = XiNet()
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval(), payload["metadata"]


def adapt_spatial_shape(source: onnx.ModelProto, size: int) -> onnx.ModelProto:
    if size < 8 or size % 4:
        raise ValueError("Size must be a multiple of 4 and >= 8")
    adjusted = copy.deepcopy(source)
    for value in list(adjusted.graph.input) + list(adjusted.graph.output):
        for dim, length in zip(value.type.tensor_type.shape.dim, (1, 3, size, size)):
            dim.Clear()
            dim.dim_value = length
    del adjusted.graph.value_info[:]
    if ([n.SerializeToString() for n in source.graph.node] !=
            [n.SerializeToString() for n in adjusted.graph.node] or
            [t.SerializeToString() for t in source.graph.initializer] !=
            [t.SerializeToString() for t in adjusted.graph.initializer]):
        raise ValueError("Shape adaptation must not change nodes or weights")
    onnx.checker.check_model(adjusted)
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--onnx", type=Path, help="Custom path for a single --style")
    parser.add_argument("--output", type=Path, help="Custom path for a single --style")
    parser.add_argument("--report", type=Path, help="Custom path for a single --style")
    args = parser.parse_args()
    if args.style == "all" and any((args.onnx, args.output, args.report)):
        parser.error("Custom paths require --style picasso or --style spaghetti")
    selected = MODELS.values() if args.style == "all" else [MODELS[args.style]]
    for spec in selected:
        source = args.onnx or spec.onnx_path
        if identify_model(source).style != spec.style:
            parser.error("--style does not match the checkpoint SHA256")
        output = args.output or spec.checkpoint_path
        report = args.report or spec.artifact_dir / "conversion.json"
        model, metadata = reconstruct(source)
        save_checkpoint(model, metadata, output)
        reloaded, _ = load_checkpoint(output)
        if not all(torch.equal(v, reloaded.state_dict()[k]) for k, v in model.state_dict().items()):
            raise RuntimeError("Checkpoint round trip changed parameters")
        metadata["checkpoint_roundtrip_exact"] = True
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"{spec.style}: copied {metadata['parameter_tensors']} tensors / {metadata['parameter_elements']} elements")
        print(f"Checkpoint: {output}; mapping: {report}")


if __name__ == "__main__":
    main()
