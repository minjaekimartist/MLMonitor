# Example models

Generate a small, deterministic weights file using Python alone:

```sh
python examples/make_models.py
```

For an actual ONNX graph with two parallel branches, install the analyzer's ONNX extra, then generate it:

```sh
python -m pip install -e './analyzer[onnx]'
python examples/make_models.py --onnx
```

Open `examples/generated/tiny-branch.onnx` with **MLMonitor: Open Model** in VS Code. It has 67 parameters and six operations:

```text
features [1,4] → Gemm [1,8] ─┬→ Relu ─┐
                            └→ Tanh ─┴→ Add → Gemm [1,3] → Softmax
```

The two matrix multiplications require 56 MACs per batch item. This excludes the elementwise operations and the Softmax cost. The equivalent safetensors fixture stores the four weight/bias tensors in 268 payload bytes. It has no execution graph.

To exercise the dynamic shape profiler:

```sh
python examples/make_models.py --onnx --dynamic-batch
python -m mlmonitor profile examples/generated/tiny-dynamic.onnx \
  --provider CPUExecutionProvider --iterations 20 --shapes '{"features":[1,4]}'
```

For PyTorch, generate a real state dictionary and export the same architecture's forward pass:

```sh
python -m pip install -e './analyzer[onnx,pytorch]'
python examples/export_pytorch.py
```

This writes `tiny-weights.pth` and `tiny-pytorch.onnx`. Inspect the `.pth` file for tensor metadata, or the `.onnx` file for the graph and inference profiling. The script saves `model.state_dict()` rather than a whole Python model object. For your own model, run ONNX export from your own trusted model definition with representative input shapes. A state dictionary alone does not encode the forward pass.

Pass `--dynamic-batch` to write `tiny-pytorch-dynamic.onnx`. Its concrete profiler input can be supplied with `--shapes '{"features":[2,4]}'`. The explicit `dynamo=False` exporter can emit a PyTorch deprecation warning; it is used here to keep this small fixture independent of additional exporter packages.

All weights are untrained. The three output scores have no assigned classes or learned meaning. Regenerate these fixtures locally; no network or model download is involved.

Generate a local Hugging Face bundle with two indexed safetensors shards:

```sh
python examples/make_huggingface_gguf.py
python -m mlmonitor analyze examples/generated/tiny-hf
```

The fixture contains 40 stored tensor elements and 160 tensor bytes. Open the directory through **MLMonitor: Open Model Folder**, or open its `model.safetensors.index.json` directly. Cross-shard row inspection uses the same tensor identifiers as the report.

To also generate a real GGUF file with F32 and Q8_0 tensors:

```sh
python -m pip install -e './analyzer[gguf]'
python examples/make_huggingface_gguf.py --gguf
python -m mlmonitor analyze examples/generated/tiny-quantized.gguf
```

The GGUF fixture stores 38 logical elements in 58 tensor bytes, including Q8_0 block overhead. It provides architecture and tensor metadata without an operation graph. These HF/GGUF fixtures are local format examples with deterministic untrained data.
