# MLMonitor

A local model explorer and compute analyzer for VS Code. Inspect Hugging Face bundles, GGUF quantization, PyTorch checkpoints, ONNX graphs, Keras, TensorFlow, TFLite, and Core ML. Measure ONNX inference using CPU, NVIDIA CUDA, or AMD ROCm execution providers, TFLite on its CPU interpreter, and Core ML across compute-unit requests on macOS.

![Model overview with architecture graph and operation inspector](docs/images/overview.png)

The extension handles the interface. A separate Python process handles model parsing and profiling, so heavy ML libraries stay outside VS Code's extension host. The analyzer also works as a standalone CLI.

## First run

Requirements: VS Code 1.95 or newer, Node.js 22 or newer for building, and Python 3.10 or newer. Use a Python release supported by your chosen optional ML packages; very new Python releases may not yet have their wheels.

```sh
npm install
npm run build
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e './analyzer[onnx,runtime,pytorch]'
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`. You can also run the environment's Python executable directly without activation.

Set **MLMonitor: Python Path** (`mlmonitor.pythonPath`) to the virtual environment's Python executable. Open this project in VS Code and press **F5** to start the Extension Development Host. Run **MLMonitor: Open Model** to choose a model, or **MLMonitor: Explore Demo Model** for a built-in example. The demo and safetensors metadata inspection need no optional Python packages.

To find the executable path after activating your environment, run `python -c "import sys; print(sys.executable)"` and paste the result into that setting. The analyzer uses this setting independently of the Python extension's selected interpreter.

To install a local build in your regular VS Code instance:

```sh
npm run package
code --install-extension mlmonitor-0.4.0.vsix
```

You can also use **Extensions → … → Install from VSIX…**. No Marketplace publication is required. Maintainers: see [publishing](docs/publishing.md).

## Track experiments locally

A small `wandb`-style tracker: your training script writes files on this machine, and the extension plots them. There is no account, server or upload.

Run **MLMonitor: Install Python Package** to install the analyzer bundled in the extension into the `mlmonitor.pythonPath` interpreter (pip may need network access for build tools). Train with that interpreter, or from a source checkout use `python -m pip install ./analyzer` in your training environment.

```python
import mlmonitor

with mlmonitor.init(project='mnist', name='baseline', config={'lr': 1e-3}) as run:
    for step in range(100):
        run.log({'loss': 1 / (step + 1)}, step=step)
```

`mlmonitor.init()`, `mlmonitor.log()` and `mlmonitor.finish()` also work without the `with` block. Open the **MLMonitor** tab in the Activity Bar and choose **Experiment runs** to compare up to six runs: metric charts, config and latest values, refreshed while a run is active. From a terminal:

```sh
python -m mlmonitor runs list
python -m mlmonitor runs show <run-id> [<run-id> ...]
```

Runs are stored under `~/.mlmonitor/runs`, one folder each; delete a folder to delete a run. To use another location, set `MLMONITOR_DIR` for training and the `mlmonitor.runsDirectory` setting to the same folder. Metrics must be numbers. Each run also records process CPU and peak memory every five seconds, plus NVIDIA GPU 0 use when `nvidia-smi` is present. A run that stops reporting for a minute without finishing shows as `crashed`. Charts downsample long series, so brief spikes can be missed. This is not compatible with the `wandb` library or service: there are no sweeps, artifacts or media logging.

## Explore a model

- **Overview:** parameter and storage totals, supported MAC estimates, operation distribution, and analysis notes.
- **Graph and layers:** follow actual tensor connections, search operations, and inspect shapes, attributes, weights, formulas, and plain-language explanations.
- **Neuron/channel inspection:** select a supported layer and output index to inspect weight statistics and samples. Numeric structure does not establish a neuron's semantic role.
- **Compute:** inspect host information and available execution providers, then run a real ONNX Runtime benchmark with synthetic all-zero inputs. Dynamic input dimensions require explicit concrete shapes.
- **Compare and export:** compare model summary values and export the report as JSON.

Use **MLMonitor: Open Model Folder** for a local Hugging Face bundle or TensorFlow SavedModel. The **Open folder** button supports the same workflow. Hugging Face `config.json` and `*.safetensors.index.json` can also be opened directly.

## Format support

| Format | Static inspection | Runtime profiling | Dependency |
| --- | --- | --- | --- |
| ONNX (`.onnx`) | Graph, IO shapes/dtypes, initializers, attributes, supported MAC estimates, supported neuron/channel weights | ONNX Runtime with generated synthetic inputs | `onnx`; `onnxruntime` for profiling |
| PyTorch state dict (`.pt`, `.pth`, `.bin`) | Named tensor metadata, storage, and supported weight samples using restricted `weights_only=True` loading; no forward graph | Export to ONNX first | `torch` |
| Hugging Face directory / safetensors shard index | Configured architecture dimensions, validated shards, complete stored tensor totals, cross-shard weight-row inspection; no recovered forward graph | Export to ONNX first | Python standard library |
| GGUF v2/v3 (`.gguf`) | Architecture metadata, tensor shapes, quantization types, logical element counts, exact packed tensor bytes; selected split only | Native llama.cpp profiling is not implemented | `gguf` |
| Keras (`.keras`, `.h5`, `.hdf5`, unzipped model directory) | Serialized layer config/connectivity and available HDF5 weight metadata; weights-only files have no graph | Export to ONNX first | `h5py` for weights; ZIP/config parsing uses standard library |
| TensorFlow GraphDef (`.pb`) / SavedModel directory | Protobuf operations, constants, signatures, and function components; SavedModel variable checkpoint weights are excluded | Export to ONNX first | `tensorflow` |
| TFLite (`.tflite`) | Subgraph operations, IO, constant buffers and quantization metadata | CPU interpreter latency (no per-operator timing, no delegates) | `tflite`, `flatbuffers`; `tensorflow`, `ai-edge-litert` or `tflite-runtime` and `numpy` to benchmark |
| Core ML (`.mlmodel`, `.mlpackage`) | Neural-network / ML Program structure and available specification metadata | macOS prediction latency per requested compute-unit set (multi-array and fixed-size image inputs; placement not observable) | `coremltools`, `numpy`; `Pillow` for image inputs |
| Safetensors (`.safetensors`) | Tensor metadata, storage, supported weight samples; no execution graph | Not applicable | Python standard library |
| PyTorch whole-model pickle / TorchScript, arbitrary pickle/joblib checkpoints | Not loaded; export to ONNX or safetensors | Not implemented | — |

Install only what you need:

```sh
python -m pip install -e ./analyzer
python -m pip install -e './analyzer[onnx,runtime,pytorch]'
python -m pip install -e './analyzer[coreml]'
python -m pip install -e './analyzer[gguf,keras,tflite,tensorflow]'
```

Core ML library/platform compatibility depends on Apple's package. Static parsing does not require claiming that a model can execute on the current machine.

## CUDA and ROCm

The **Compute** view separates GPU inventory from installed execution providers. NVIDIA discovery uses `nvidia-smi`; AMD discovery uses `rocm-smi` or `amd-smi`. It reports device names, total VRAM, and drivers when the utilities are present. Select the execution provider, GPU device ID, and **Allow CPU fallback** policy before benchmarking. The report records observed providers from the runtime trace and marks requested-provider execution as verified or unverified.

For NVIDIA, create a separate environment and install the CUDA extra. Do not combine the CPU `runtime` extra with the CUDA runtime in the same environment:

```sh
python -m venv .venv-cuda
source .venv-cuda/bin/activate
python -m pip install -e './analyzer[cuda]'
python -m mlmonitor profile examples/generated/tiny-branch.onnx \
  --provider CUDAExecutionProvider --device-id 0 --no-cpu-fallback
```

Point `mlmonitor.pythonPath` at this environment. Use a compatible NVIDIA driver, CUDA and cuDNN installation as described in [ONNX Runtime's CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). The CUDA runtime is not available on macOS.

For AMD, install the matching AMD-provided ONNX Runtime/MIGraphX build following the [MIGraphX setup guide](https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html), then install `./analyzer[rocm]` in that environment. The `rocm` extra supplies model dependencies and leaves the vendor runtime installation to you. Current AMD environments use `MIGraphXExecutionProvider`; `ROCMExecutionProvider` remains supported for older installations. ONNX Runtime [removed the legacy ROCm provider in version 1.23](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html).

```sh
python -m mlmonitor profile examples/generated/tiny-branch.onnx \
  --provider MIGraphXExecutionProvider --device-id 0 --no-cpu-fallback
```

Disabling CPU fallback rejects unsupported CPU placement instead of silently treating it as GPU execution. Inventory indices can differ from runtime-visible device IDs when device-visibility environment variables remap GPUs. End-to-end latency includes host/device transfers, output copies and profiling overhead. These are ONNX execution backends; Hugging Face and GGUF inspection does not execute Transformers or llama.cpp.

## Validating a GPU host

CUDA and ROCm paths can only be proven on a machine with that hardware. Run the self-check there:

```sh
python -m mlmonitor doctor --provider CUDAExecutionProvider --device-id 0
python -m mlmonitor doctor --provider MIGraphXExecutionProvider --device-id 0
```

It benchmarks a generated MatMul chain with CPU fallback disabled and prints one pass/fail line per layer: runtime provider listed, GPU inventory, requested device present, benchmark completes, trace confirms the provider ran operators, and vendor telemetry returned GPU utilization. The process exits non-zero when any check fails, so it can gate a self-hosted CI job. The NVIDIA path (`nvidia-smi`) and the AMD paths (`amd-smi`, `rocm-smi`) are covered by parser tests on sample output; they have not been run against physical GPUs by the project's maintainers, so a failing check on real hardware is a useful bug report.

## Resource telemetry

Each benchmark also samples resource use during the measured runs: analyzer-process CPU percent, peak process memory, and, for GPU providers, device utilization and memory from `nvidia-smi` or `amd-smi`/`rocm-smi`. Runs shorter than about a quarter second yield one coarse CPU reading (none under 50 ms) and no GPU samples; use more iterations or larger inputs. GPU figures cover the whole device, including other processes, and utilization means kernels were running, not that the chip was saturated. macOS GPU and Neural Engine counters need root (`powermetrics`) and are not collected.

## Standalone analyzer

Commands print JSON for automation or use outside the editor:

```sh
python -m mlmonitor demo
python -m mlmonitor hardware
python -m mlmonitor analyze examples/generated/tiny-branch.onnx
python -m mlmonitor analyze examples/generated/tiny-hf
python -m mlmonitor analyze examples/generated/tiny-quantized.gguf
python -m mlmonitor profile examples/generated/tiny-branch.onnx \
  --provider CPUExecutionProvider --iterations 20
python -m mlmonitor neuron examples/generated/tiny-branch.onnx --node node-0 --index 0
```

Generate actual small fixtures with `python examples/make_models.py --onnx`, or use `python examples/export_pytorch.py` to save a PyTorch state dictionary and export its graph. See [examples](examples/README.md). Node identifiers come from the analysis report; use that report's `nodes[].id` when inspecting your own model.
Generate a sharded Hugging Face fixture and a quantized GGUF fixture with `python examples/make_huggingface_gguf.py --gguf`.

## Size limits

Static inspection rejects single files over 512 MiB (ONNX, PyTorch, Keras, TensorFlow, TFLite); store large ONNX weights as external data, and use safetensors for large PyTorch weights. Safetensors and GGUF read headers only, so multi-GiB files analyze in well under a second. Single-unit weight inspection reads one row or channel: from memory-mapped external data, or from raw bytes already held by the parsed `.onnx`. Tensors stored in ONNX typed fields (not raw bytes) above 64 million elements are refused. The analyzer test suite has loose time and memory budgets for these paths (`analyzer/tests/test_scale_budget.py`).

## Measurement limits

Static operation counts and tensor sizes are estimates, not measured latency or peak memory. Unknown shapes and unsupported operators limit coverage. Provider availability is distinct from actual operator placement; the profiler shows the provider information present in ONNX Runtime's trace. Wall-clock latency excludes three warmup runs; per-operator trace totals include warmup. Profiling overhead and output materialization affect timings. TFLite and Core ML benchmarks report end-to-end latency only; they carry no operator breakdown or placement evidence. Sampled GPU utilization comes from vendor utilities (see Resource telemetry). This version does not read Neural Engine utilization, energy, or Core ML compute plans. Synthetic benchmark inputs do not validate model accuracy.

Models stay local. PyTorch inspection uses the restricted tensor loader and rejects unsupported model objects; it does not execute your model's Python code. To inspect a PyTorch forward graph, export it to ONNX from your own trusted model definition and example inputs. See [architecture and measurement limits](docs/architecture.md) for the process boundary, definitions, and interpretation limits.
Hugging Face inspection reads local configuration and safetensors headers without importing Transformers or custom model code. GGUF uses a memory-mapped reader without dequantizing tensors. Keras configuration is parsed without deserializing layer classes, and TensorFlow/TFLite graphs are inspected without running them.

## Development

```sh
npm run check
npm test
python -m unittest discover -s analyzer/tests -v
npx playwright install chromium
npm run test:ui        # bundle against injected fixtures
npm run test:ui:real   # bundle against the real analyzer (ONNX benchmark, 400-node graph, TFLite/Core ML)
npm run test:host      # extension inside a real VS Code (downloads it on first run)
```

Install the optional analyzer extras to run ONNX integration coverage; dependency-free tests remain usable without them.
`npm test` uses the active virtual environment, or `MLMONITOR_PYTHON` when set. The browser smoke test checks the bundled interface under its content security policy and saves screenshots in `artifacts/`.
GPU provider configuration, discovery and fallback tests use controlled fixtures. Native CUDA/ROCm validation requires a compatible GPU host; it cannot be established by the macOS CPU test run.

Upstream references: [VS Code webviews](https://code.visualstudio.com/api/extension-guides/webview), [ONNX Runtime profiling](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html), [Core ML utilities](https://apple.github.io/coremltools/docs-guides/source/mlmodel-utilities.html), and [safetensors format](https://github.com/huggingface/safetensors#format).
