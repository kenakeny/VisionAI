"""Export VisionAI's VGG11 checkpoint to ONNX (+ optional INT8 quantization) and benchmark CPU latency.

Usage:
    python -m scripts.export_onnx
    python -m scripts.export_onnx --quantize --runs 10
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from api.config import settings
from api.services.loader import NUM_CLASSES, weights_available


def build_vgg11(weights_path: Path) -> nn.Module:
    if not weights_available(weights_path):
        raise FileNotFoundError(f"VGG11 weights unavailable at {weights_path}. Run git lfs pull.")
    model = models.vgg11()
    model.classifier[6] = nn.Linear(4096, NUM_CLASSES)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.eval()


def export_vgg11_onnx(weights_path: Path, output_path: Path, opset: int = 17) -> Path:
    model = build_vgg11(weights_path)
    dummy = torch.randn(1, 3, 224, 224)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
    )
    return output_path


def quantize_dynamic_int8(onnx_path: Path, quantized_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(quantized_path),
        weight_type=QuantType.QUInt8,
    )
    return quantized_path


def benchmark_models(weights_path: Path, onnx_paths: list[Path], runs: int = 5) -> None:
    sample = torch.randn(1, 3, 224, 224)
    pt_model = build_vgg11(weights_path)
    with torch.inference_mode():
        pt_model(sample)  # warmup
        t0 = time.perf_counter()
        for _ in range(runs):
            pt_model(sample)
        pt_ms = (time.perf_counter() - t0) * 1000 / runs
    pt_mb = weights_path.stat().st_size / (1024 * 1024)
    print(f"PyTorch FP32 | {pt_mb:6.1f} MiB | {pt_ms:7.1f} ms/img")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed — skipping ONNX runtime benchmark.")
        return

    sample_np = sample.numpy()
    for path in onnx_paths:
        if not path.is_file():
            continue
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = session.get_inputs()[0].name
        session.run(None, {inp: sample_np})  # warmup
        t0 = time.perf_counter()
        for _ in range(runs):
            session.run(None, {inp: sample_np})
        ort_ms = (time.perf_counter() - t0) * 1000 / runs
        ort_mb = path.stat().st_size / (1024 * 1024)
        speedup = pt_ms / ort_ms if ort_ms > 0 else 0.0
        print(f"ONNX ({path.name}) | {ort_mb:6.1f} MiB | {ort_ms:7.1f} ms/img ({speedup:.2f}x)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VGG11 to ONNX and benchmark CPU inference.")
    parser.add_argument("--weights", type=Path, default=settings.cls_accuracy_path)
    parser.add_argument("--output", type=Path, default=settings.models_dir / "vgg11.onnx")
    parser.add_argument("--quantize", action="store_true", help="Also emit dynamic INT8 quantized ONNX.")
    parser.add_argument("--runs", type=int, default=5, help="Benchmark iterations per runtime.")
    args = parser.parse_args()

    exported = export_vgg11_onnx(args.weights, args.output)
    print(f"Exported FP32 ONNX: {exported}")
    artifacts = [exported]

    if args.quantize:
        q_path = args.output.with_suffix(".int8.onnx")
        quantize_dynamic_int8(exported, q_path)
        print(f"Exported INT8 ONNX: {q_path}")
        artifacts.append(q_path)

    benchmark_models(args.weights, artifacts, runs=args.runs)


if __name__ == "__main__":
    main()
