# Changelog

## 0.3.0

- Graph view pages through large models and recenters on the selected layer instead of showing only the first 120 operations.
- TFLite (CPU interpreter) and Core ML (per compute-unit request, macOS) latency benchmarks, with explicit statements that neither provides operator timing or placement evidence.
- Benchmarks sample resource use during measured runs: process CPU, peak memory, and GPU utilization/memory via `nvidia-smi`, `amd-smi` or `rocm-smi`.
- `python -m mlmonitor doctor` validates an accelerator end to end on a GPU host (exit status reflects pass/fail).
- Integration test that loads the extension in a real VS Code (`npm run test:host`).

## 0.2.0

- Hugging Face, GGUF, Keras, TensorFlow, TFLite and Core ML static inspection; CUDA/ROCm provider selection with strict no-fallback verification.

## 0.1.0

- Initial ONNX and PyTorch state-dict inspection with a local Python analyzer.
