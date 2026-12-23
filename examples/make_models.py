#!/usr/bin/env python3
"""Generate deterministic, untrained fixtures. Safetensors needs only Python."""

from __future__ import annotations

import argparse
import json
import random
import struct
from pathlib import Path


def weights() -> dict[str, tuple[list[int], list[float]]]:
    rng = random.Random(42)
    return {
        "encoder.weight": ([8, 4], [rng.gauss(0, 0.25) for _ in range(32)]),
        "encoder.bias": ([8], [0.0] * 8),
        "head.weight": ([3, 8], [rng.gauss(0, 0.25) for _ in range(24)]),
        "head.bias": ([3], [0.0] * 3),
    }


def make_safetensors(destination: Path) -> None:
    tensors = weights()
    header: dict[str, object] = {
        "__metadata__": {
            "description": "Untrained MLMonitor inspection fixture; no learned semantic meaning",
            "generator": "MLMonitor examples/make_models.py",
        }
    }
    payload = bytearray()
    for name, (shape, values) in tensors.items():
        begin = len(payload)
        payload.extend(struct.pack("<" + "f" * len(values), *values))
        header[name] = {
            "dtype": "F32", "shape": shape, "data_offsets": [begin, len(payload)]
        }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    destination.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def make_onnx(destination: Path, dynamic_batch: bool) -> None:
    try:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as exc:
        raise SystemExit(
            "ONNX generation needs the optional dependencies: "
            "python -m pip install -e './analyzer[onnx]'"
        ) from exc

    batch: int | str = "batch" if dynamic_batch else 1
    tensors = [
        numpy_helper.from_array(np.array(values, dtype=np.float32).reshape(shape), name)
        for name, (shape, values) in weights().items()
    ]
    nodes = [
        helper.make_node("Gemm", ["features", "encoder.weight", "encoder.bias"],
                         ["hidden"], name="encoder", transB=1),
        helper.make_node("Relu", ["hidden"], ["positive"], name="positive_features"),
        helper.make_node("Tanh", ["hidden"], ["bounded"], name="bounded_features"),
        helper.make_node("Add", ["positive", "bounded"], ["combined"], name="merge"),
        helper.make_node("Gemm", ["combined", "head.weight", "head.bias"],
                         ["logits"], name="head", transB=1),
        helper.make_node("Softmax", ["logits"], ["scores"], name="scores", axis=1),
    ]
    graph = helper.make_graph(
        nodes, "MLMonitor branched example",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [batch, 4])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [batch, 3])],
        initializer=tensors,
    )
    model = helper.make_model(
        graph, producer_name="MLMonitor example generator",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    # IR 9 works with older supported ONNX Runtime releases as well.
    model.ir_version = 9
    model.doc_string = "Untrained deterministic fixture; scores have no class semantics."
    onnx.checker.check_model(model)
    onnx.save(model, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "generated")
    parser.add_argument("--onnx", action="store_true", help="also generate a branched ONNX graph")
    parser.add_argument("--dynamic-batch", action="store_true", help="use a symbolic ONNX batch dimension")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    safe_path = args.output / "tiny-weights.safetensors"
    make_safetensors(safe_path)
    print(safe_path)
    if args.onnx:
        onnx_path = args.output / ("tiny-dynamic.onnx" if args.dynamic_batch else "tiny-branch.onnx")
        make_onnx(onnx_path, args.dynamic_batch)
        print(onnx_path)


if __name__ == "__main__":
    main()
