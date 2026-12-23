#!/usr/bin/env python3
"""Create a real PyTorch state_dict and export its explicit forward graph to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "generated")
    parser.add_argument("--dynamic-batch", action="store_true")
    args = parser.parse_args()
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise SystemExit(
            "Install optional dependencies: python -m pip install -e './analyzer[onnx,pytorch]'"
        ) from exc

    from make_models import weights

    class TinyNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(4, 8)
            self.head = nn.Linear(8, 3)

        def forward(self, features):
            hidden = self.encoder(features)
            combined = torch.relu(hidden) + torch.tanh(hidden)
            return torch.softmax(self.head(combined), dim=1)

    model = TinyNetwork().eval()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            shape, values = weights()[name]
            tensor.copy_(torch.tensor(values, dtype=torch.float32).reshape(shape))
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "tiny-weights.pth"
    graph = args.output / ("tiny-pytorch-dynamic.onnx" if args.dynamic_batch else "tiny-pytorch.onnx")
    # Save only named tensors; never save or load an arbitrary model object.
    torch.save(model.state_dict(), checkpoint)
    torch.onnx.export(
        model, (torch.zeros(1, 4),), graph,
        input_names=["features"], output_names=["scores"],
        opset_version=17, dynamo=False,
        dynamic_axes={"features": {0: "batch"}, "scores": {0: "batch"}}
        if args.dynamic_batch else None,
    )
    print(checkpoint)
    print(graph)


if __name__ == "__main__":
    main()
