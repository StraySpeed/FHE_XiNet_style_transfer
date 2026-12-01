"""Compare reconstructed PyTorch against the original ONNX at 128x128."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
import PIL
import torch

from .assets import (DEFAULT_IMAGE, MODELS, IMAGE_SHA256, identify_model,
                     sha256, verify_sha256)
from .conversion import adapt_spatial_shape, load_checkpoint, load_source
from fhe_xinet.teacher import IMPLEMENTATION, XiNet

ATOL = 1e-3
RTOL = 1e-5
# Output is multiplied by 255. Keep the strict diagnostic, but also report an
# explicit sub-pixel acceptance envelope for cross-runtime float32 reductions.
PIXEL_ATOL = 0.02
PIXEL_MAE = 0.001


def face_input(image_path: str | Path, size: int = 128) -> np.ndarray:
    verify_sha256(image_path, IMAGE_SHA256)
    with Image.open(image_path) as source:
        face = source.convert("RGB").crop((125, 0, 325, 200))
    face = face.resize((size, size), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(face)[:, :, ::-1].transpose(2, 0, 1)[None],
                                dtype=np.float32)


def input_cases(image_path: str | Path, size: int = 128) -> dict[str, np.ndarray]:
    shape = (1, 3, size, size)
    grid_y, grid_x = np.indices((size, size))
    ramp = np.stack([grid_x, grid_y, (grid_x + grid_y) / 2.0])[None] * (255 / (size - 1))
    checker = np.broadcast_to(((grid_x + grid_y) % 2) * 255, shape)
    return {
        "face": face_input(image_path, size),
        "black": np.zeros(shape, np.float32),
        "white": np.full(shape, 255, np.float32),
        "gray": np.full(shape, 127.5, np.float32),
        "channel_ramp": np.ascontiguousarray(ramp, dtype=np.float32),
        "checkerboard": np.ascontiguousarray(checker, dtype=np.float32),
        **{f"random_{seed}": np.random.default_rng(seed).uniform(0, 255, shape).astype(np.float32)
           for seed in (42, 2026)},
    }


def make_session(model: onnx.ModelProto, threads: int = 2, optimize: bool = True):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize
                                     else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    opts.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), opts,
                               providers=["CPUExecutionProvider"])


def traced_onnx(source: onnx.ModelProto, model: XiNet):
    traced = copy.deepcopy(source)
    nodes = {n.name: n for n in traced.graph.node}
    outputs = {v.name for v in traced.graph.output}
    names = {}
    for node_name in model.onnx_module_map():
        name = nodes[node_name].output[0]
        names[node_name] = name
        if name not in outputs:
            traced.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
            outputs.add(name)
    return traced, names


def torch_with_trace(model: XiNet, x: np.ndarray):
    captured = {}
    handles = []
    modules = dict(model.named_modules())

    def hook_for(name):
        def hook(_module, _inputs, output):
            captured[name] = output.detach().cpu().numpy().copy()
        return hook

    try:
        for name, module_path in model.onnx_module_map().items():
            handles.append(modules[module_path].register_forward_hook(hook_for(name)))
        with torch.inference_mode():
            result = model(torch.from_numpy(x)).cpu().numpy().copy()
    finally:
        for handle in handles:
            handle.remove()
    return result, captured


def metrics(actual: np.ndarray, expected: np.ndarray, atol=ATOL, rtol=RTOL) -> dict:
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    if actual.shape != expected.shape or not finite:
        return {"shape": list(actual.shape), "expected_shape": list(expected.shape),
                "finite": finite, "allclose": False, "max_abs_error": None, "mae": None}
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    return {"shape": list(actual.shape), "finite": finite,
            "allclose": bool(np.all(error <= tolerance)),
            "bitwise_equal": bool(np.array_equal(actual, expected)),
            "max_abs_error": float(error.max()), "mae": float(error.mean()),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "max_tolerance_ratio": float(np.max(error / tolerance)),
            "mismatched_elements": int(np.count_nonzero(error > tolerance))}


def output_metrics(actual: np.ndarray, expected: np.ndarray) -> dict:
    result = metrics(actual, expected, PIXEL_ATOL, 0)
    result["strict_allclose"] = metrics(actual, expected)["allclose"]
    result["passed"] = bool(result["allclose"] and result["mae"] <= PIXEL_MAE)
    return result


def rgb_image(x: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(x[0].transpose(1, 2, 0)[:, :, ::-1], 0, 255).astype(np.uint8))


def save_face_artifacts(folder: Path, x, expected, actual, comparison_metrics, style):
    images = {}
    for name, value in [("input", x), ("onnx", expected), ("pytorch", actual)]:
        np.save(folder / f"face_{name}_float32_bgr_nchw.npy", value)
        images[name] = rgb_image(value)
        images[name].save(folder / f"face_{name}_128.png")
    canvas = Image.new("RGB", (832, 350), "#f3f5f7")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    for i, name in enumerate(("input", "onnx", "pytorch")):
        left = 16 + i * 272
        draw.text((left, 12), {"input": "Input 128 x 128", "onnx": f"ONNX {style}", "pytorch": f"PyTorch {style}"}[name],
                  font=font, fill="#172033")
        canvas.paste(images[name].resize((256, 256), Image.Resampling.NEAREST), (left, 42))
    draw.text((16, 310), f"Float32 max error: {comparison_metrics['max_abs_error']:.7g}   "
              f"MAE: {comparison_metrics['mae']:.7g}   Plaintext CPU; no FHE",
              font=font, fill="#172033")
    canvas.save(folder / "comparison.png")


def validate(onnx_path: Path, checkpoint: Path, image_path: Path, output_dir: Path,
             threads: int = 2) -> dict:
    if threads < 1:
        raise ValueError("threads must be >= 1")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    model, metadata = load_checkpoint(checkpoint)
    source = load_source(onnx_path)
    if metadata["source_sha256"] != sha256(onnx_path):
        raise ValueError("Checkpoint provenance does not match reference ONNX")
    adjusted = adapt_spatial_shape(source, 128)
    baseline = make_session(adjusted, threads, optimize=True)
    traced, trace_names = traced_onnx(adjusted, model)
    diagnostic = make_session(traced, threads, optimize=False)
    diagnostic_names = [output.name for output in diagnostic.get_outputs()]
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, x in input_cases(image_path).items():
        expected = baseline.run(None, {baseline.get_inputs()[0].name: x})[0]
        actual, torch_layers = torch_with_trace(model, x)
        onnx_values = dict(zip(diagnostic_names,
                              diagnostic.run(None, {diagnostic.get_inputs()[0].name: x})))
        final = output_metrics(actual, expected)
        layers = [{"onnx_node": node, "torch_module": module,
                   **(output_metrics(torch_layers[node], onnx_values[trace_names[node]])
                      if module == "output_scale" else
                      metrics(torch_layers[node], onnx_values[trace_names[node]]))}
                  for node, module in model.onnx_module_map().items()]
        cases.append({"name": name, "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                      "input_shape": list(x.shape), "final": final, "layers": layers,
                      "onnx_optimization_control": output_metrics(onnx_values[adjusted.graph.output[0].name], expected),
                      "all_layers_passed": all(row.get("passed", row["allclose"]) for row in layers)})
        if name == "face" and final["finite"]:
            save_face_artifacts(output_dir, x, expected, actual, final, metadata["style"])
        print(f"{name}: max={final['max_abs_error']}, mae={final['mae']}, "
              f"pixel_pass={final['passed']}, strict={final['strict_allclose']}, "
              f"layers={cases[-1]['all_layers_passed']}", flush=True)
    passed = all(c["final"]["passed"] and c["all_layers_passed"] for c in cases)
    finite_errors = [c["final"]["max_abs_error"] for c in cases if c["final"]["finite"]]
    report = {
        "passed": passed, "fhe": False, "style": metadata["style"],
        "implementation": IMPLEMENTATION,
        "checkpoint_implementation": metadata["implementation"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_size": 128, "case_count": len(cases), "boundaries_per_case": len(trace_names),
        "tolerance": {
            "intermediate_and_strict_diagnostic": {"atol": ATOL, "rtol": RTOL},
            "final_pixel_acceptance": {"atol": PIXEL_ATOL, "rtol": 0, "max_mae": PIXEL_MAE},
            "rule": "abs(actual-reference) <= atol + rtol*abs(reference)",
            "rationale": "Retain the Picasso baseline's predeclared pixel tolerance for both styles. Preserve strict diagnostics and ONNX optimization controls; do not change thresholds per style.",
        },
        "strict_final_pass_count": sum(c["final"]["strict_allclose"] for c in cases),
        "worst_final_max_abs_error": max(finite_errors) if len(finite_errors) == len(cases) else None,
        "source_sha256": sha256(onnx_path), "checkpoint_sha256": sha256(checkpoint),
        "source_commit": metadata["source_commit"], "image_sha256": sha256(image_path),
        "shape_adaptation": "Input/output shape metadata only; nodes and initializers byte-identical",
        "preprocessing": "astronaut RGB crop (125,0,325,200), BILINEAR resize, BGR NCHW float32 [0,255]",
        "comparison": "Float32 before clipping, uint8 conversion or color conversion",
        "final_reference": "ONNX Runtime CPU, ORT_ENABLE_ALL, original graph outputs",
        "layer_reference": "Separate ONNX Runtime CPU graph exposing 46 outputs, ORT_DISABLE_ALL",
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                     "numpy": np.__version__, "Pillow": PIL.__version__},
        "runtime": {"platform": platform.platform(), "processor": platform.processor(),
                    "threads": threads, "torch_interop_threads": torch.get_num_interop_threads(),
                    "ort_interop_threads": 1, "torch_mkldnn": torch.backends.mkldnn.enabled,
                    "providers": baseline.get_providers()},
        "cases": cases,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Parity {'PASS' if passed else 'FAIL'}: {output_dir / 'report.json'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--onnx", type=Path, help="Custom path for a single --style")
    parser.add_argument("--checkpoint", type=Path, help="Custom path for a single --style")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output-dir", type=Path, help="Custom path for a single --style")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.style == "all" and any((args.onnx, args.checkpoint, args.output_dir)):
        parser.error("Custom paths require --style picasso or --style spaghetti")
    torch.set_num_interop_threads(1)
    selected = MODELS.values() if args.style == "all" else [MODELS[args.style]]
    reports = []
    for spec in selected:
        source = args.onnx or spec.onnx_path
        if identify_model(source).style != spec.style:
            parser.error("--style does not match the reference ONNX")
        report = validate(source, args.checkpoint or spec.checkpoint_path, args.image,
                          args.output_dir or spec.artifact_dir / "parity_128", args.threads)
        reports.append(report)
    if not all(r["passed"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
