# Architecture and measurement limits

MLMonitor keeps VS Code as the interface and runs model inspection in a separate Python process. The same analyzer is usable from a terminal. This avoids putting ONNX, NumPy, Core ML, and model tensors inside the extension host.

```mermaid
flowchart LR
  V[VS Code commands] --> H[Extension host]
  W[Webview: graph and inspector] <-->|typed messages| H
  H -->|spawn Python, explicit arguments| P[Analyzer CLI]
  P --> S[Safetensors header reader]
  P --> T[Optional restricted PyTorch tensor loader]
  P --> O[Optional ONNX / Core ML readers]
  P --> F[Hugging Face shards / GGUF / Keras / TensorFlow / TFLite]
  P --> R[Optional ONNX Runtime profiler]
  P -->|JSON on stdout| H
```

The host controls file selection and process execution. The webview receives a report and sends narrowly scoped actions; it cannot directly read workspace files. The extension uses local webview assets and a content security policy, following the [VS Code webview security guidance](https://code.visualstudio.com/api/extension-guides/webview#security). Cancellation terminates the active analyzer process.

## What a report means

| Value | Interpretation |
| --- | --- |
| Parameters | Stored tensor elements, not an estimate of model quality or active parameters in conditional execution. |
| Weight bytes | Tensor storage estimate. File bytes can additionally include graph metadata, padding, or external assets. |
| MACs | Static estimates for supported matrix/convolution operators with known shapes. One MAC is one multiply plus accumulation. Other costs and unknown dimensions require caution. |
| Activation bytes | Static tensor-size estimate. It is not peak resident memory, allocator overhead, or a liveness-aware memory plan. |
| Available provider | The installed runtime advertises that provider. This does not guarantee a particular model or operation runs on its accelerator. |
| Profile latency | Measured wall-clock time for this machine, all-zero synthetic inputs, provider configuration, and iteration count. Three warmup runs are excluded. Profiling overhead and output materialization remain included. |
| Profile node/provider | Events returned by ONNX Runtime, including warmup and measured runs. Optimizations can fuse or remove original graph operations. |
| Neuron/channel weights | Numeric statistics of the selected output unit's parameters. They explain its calculation, not the semantic feature it learned. |

ONNX Runtime emits timing traces with operator data; see its [profiling documentation](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html). Timings are not GPU utilization percentages, kernel occupancy, energy consumption, or live NPU telemetry. Provider fallback means the requested provider and actual per-operation provider can differ.

CUDA, MIGraphX and legacy ROCm requests pass the selected `device_id` to the execution provider. Session initialization retries are disabled, and a missing requested provider is rejected. With CPU fallback disabled, the analyzer also sets `session.disable_cpu_ep_fallback` and rejects traces containing CPU operator execution. `placement.verified` means the requested provider appeared in trace events; absent evidence is reported as unverified. GPU identity/VRAM/driver discovery and advertised runtime availability are separate fields, neither of which establishes model placement. GPU latency includes host/device transfers and output materialization.

TFLite and Core ML benchmarks (`native_profiling.py`) time wall-clock inference with synthetic all-zero inputs. TFLite runs the CPU interpreter; the Python API exposes neither per-operator timings nor delegate placement, so the report has no operator rows and no `placement` field. Core ML runs `MLModel.predict` for one requested compute-unit set (CPU, CPU+GPU, CPU+Neural Engine, all); Core ML chooses placement itself, so a request is not evidence of where operations ran. Dynamic input dimensions need explicit shapes, as with ONNX.

Core ML static inspection reads a specification. The configured or available compute units do not prove where an operation executes. Apple provides separate [model utilities and compute-plan APIs](https://apple.github.io/coremltools/docs-guides/source/mlmodel-utilities.html); this version does not claim Core ML device placement or hardware-counter measurements.

## Model interpretation

Operator explanations describe standard mathematical behavior. A dense unit computes a weighted combination; an activation transforms its input; a convolution channel applies a learned filter. Determining that a particular neuron detects a semantic concept requires suitable inputs and evidence such as activation probes, interventions, or attribution experiments. Static weight statistics alone do not provide that evidence.

Safetensors stores tensors rather than an executable architecture. MLMonitor can report names, shapes, dtypes, parameter counts, and supported weight samples, but cannot reconstruct the forward pass from weights alone. Its reader follows the [safetensors file format](https://github.com/huggingface/safetensors#format).

Hugging Face bundles use the local [checkpoint shard index](https://huggingface.co/docs/transformers/main/en/big_models#sharded-checkpoints) to resolve tensors across safetensors files. Each mapping is checked against the actual shard headers. Paths stay within the bundle and duplicated/missing tensors are rejected. Configuration dimensions are displayed as declared metadata, rather than fabricated operation connectivity.

The optional GGUF reader memory-maps the selected file and reports logical tensor elements and packed storage sizes, including quantization block overhead. Its dimension order follows the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), which can differ from framework array order. Split-file totals cover the selected file only; quantized units are not dequantized for neuron inspection.

Keras ZIP/HDF5 readers inspect serialized layer configuration and datasets without reconstructing layer classes. TensorFlow readers parse GraphDef/SavedModel protobufs without restoring variables or executing graph functions; SavedModel counts can undercount checkpoint weights, and function components include initialization functions. TFLite reads serialized subgraphs and constant buffers without loading an interpreter or delegates. Their reports state these coverage limits. Runtime profiling uses ONNX exports; native Transformers, llama.cpp, TensorFlow and TFLite execution is outside this version's profiler.

## Local execution

The extension does not upload models or use a hosted inference service. Optional Python libraries are installed by the user in the interpreter they choose. Model execution is initiated explicitly through profiling. PyTorch state dictionaries use `torch.load(..., weights_only=True)`; unsupported object checkpoints and TorchScript are rejected. The restricted loader reduces code-execution exposure but is not a process or resource sandbox; see [PyTorch serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization). For execution graphs, export to ONNX from your own trusted model definition and example inputs; a state dictionary does not describe forward-pass control flow.

For large models, metadata inspection is generally cheaper than inference. ONNX shape inference and graph parsing still use memory, and profiling loads weights and allocates tensors in the Python process. Treat process limits and cancellation as operational controls, not an OS sandbox.
