# Changelog

## 0.4.0

- Local experiment tracking: `mlmonitor.init` / `log` / `finish`, `python -m mlmonitor runs`, and an Experiments view comparing runs. Files stay on this machine.
- MLMonitor tab in the Activity Bar.
- **MLMonitor: Install Python Package** installs the bundled analyzer into your interpreter.
- The VSIX no longer includes the analyzer's tests.

## 0.3.0

- Windows: the analyzer no longer crashes on import (`resource` is POSIX-only), peak memory uses `GetProcessMemoryInfo`, large-tensor column reads fall back to seek+read where `os.pread` is missing, and the default interpreter is `python` instead of `python3`. A Windows CI job runs the analyzer tests.
- Graph view pages through large models and recenters on the selected layer instead of showing only the first 120 operations.
- TFLite (CPU interpreter) and Core ML (per compute-unit request, macOS) latency benchmarks, with explicit statements that neither provides operator timing or placement evidence.
- Benchmarks sample resource use during measured runs: process CPU, peak memory, and GPU utilization/memory via `nvidia-smi`, `amd-smi` or `rocm-smi`.
- `python -m mlmonitor doctor` validates an accelerator end to end on a GPU host (exit status reflects pass/fail).
- Core ML benchmarks accept fixed-size image inputs (black image; needs Pillow).
- Single-unit inspection works on large ONNX tensors: external data is memory-mapped, in-file raw weights are viewed without a copy.
- Scale budgets in the Python suite, and a UI test (`npm run test:ui:real`) that drives the real analyzer for ONNX, TFLite and Core ML.
- Integration test that loads the extension in a real VS Code (`npm run test:host`).

## 0.2.0

- Hugging Face, GGUF, Keras, TensorFlow, TFLite and Core ML static inspection; CUDA/ROCm provider selection with strict no-fallback verification.

## 0.1.0

- Initial ONNX and PyTorch state-dict inspection with a local Python analyzer.
