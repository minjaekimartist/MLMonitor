from __future__ import annotations

import json
import math
import statistics
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from .common import AnalysisError, checked_path, dependency
from .formats import load_onnx
from .telemetry import Telemetry
from .backends import GPU_PROVIDERS, provider_setup, unavailable_provider_message

MAX_INPUT_BYTES = 256 * 1024 * 1024


def profile(value, provider='CPUExecutionProvider', iterations=20, shapes=None, device_id=0, allow_cpu_fallback=True):
    path = checked_path(value)
    suffix = path.suffix.lower()
    if suffix not in {'.onnx', '.tflite', '.mlmodel', '.mlpackage'}:
        raise AnalysisError('Runtime profiling supports ONNX, TFLite and Core ML. Export other formats to ONNX first.')
    if type(iterations) is not int or not 1 <= iterations <= 200:
        raise AnalysisError('Iterations must be an integer from 1 to 200.')
    if shapes is None:
        shapes = {}
    if not isinstance(shapes, dict):
        raise AnalysisError('Input shapes must be a JSON object keyed by input tensor name.')
    if suffix != '.onnx':
        from . import native_profiling
        if suffix == '.tflite':
            return native_profiling.profile_tflite(path, iterations, shapes, provider)
        return native_profiling.profile_coreml(path, iterations, shapes, provider)
    requested_providers, provider_options = provider_setup(provider, device_id, allow_cpu_fallback)
    load_onnx(path)  # Validate external-data paths before handing the model to a runtime.
    np = dependency('numpy', 'profile')
    try:
        ort = dependency('onnxruntime', 'profile')
    except AnalysisError as exc:
        if provider in GPU_PROVIDERS:
            raise AnalysisError(unavailable_provider_message(provider, [])) from exc
        raise
    available = ort.get_available_providers()
    if provider not in available:
        raise AnalysisError(unavailable_provider_message(provider, available))
    # Windows keeps the ORT trace file locked while the session lives, so cleanup after an early error must not raise.
    with tempfile.TemporaryDirectory(prefix='mlmonitor-profile-', ignore_cleanup_errors=True) as tmp:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(tmp) / 'trace')
        options.log_severity_level = 3
        options.intra_op_num_threads = min(8, __import__('os').cpu_count() or 1)
        if provider != 'CPUExecutionProvider' and not allow_cpu_fallback:
            options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
        try:
            session = ort.InferenceSession(str(path), sess_options=options, providers=requested_providers, enable_fallback=False)
        except Exception as exc:
            raise AnalysisError(f'{provider} could not initialize on device {device_id}. Check the runtime build, driver/library compatibility, device visibility, and CPU-fallback policy. Detail: {str(exc)[:1200]}') from exc
        # Also protects older ORT releases where the constructor kwarg is ignored.
        session.disable_fallback()
        if provider not in session.get_providers():
            raise AnalysisError(f'{provider} failed to initialize; benchmark cancelled instead of silently reporting a different provider.')
        dtype_map = {'tensor(float)': np.float32, 'tensor(double)': np.float64, 'tensor(float16)': np.float16, 'tensor(int64)': np.int64, 'tensor(int32)': np.int32, 'tensor(int16)': np.int16, 'tensor(int8)': np.int8, 'tensor(uint64)': np.uint64, 'tensor(uint32)': np.uint32, 'tensor(uint16)': np.uint16, 'tensor(uint8)': np.uint8, 'tensor(bool)': np.bool_}
        feed, used_shapes = {}, {}
        total = 0
        names = {i.name for i in session.get_inputs()}
        if set(shapes) - names:
            raise AnalysisError(f'Unknown input shape names: {", ".join(sorted(set(shapes) - names))}')
        for info in session.get_inputs():
            dtype = dtype_map.get(info.type)
            if dtype is None:
                raise AnalysisError(f'Unsupported synthetic input dtype {info.type} for {info.name}; use a dedicated representative-input benchmark.')
            shape = shapes.get(info.name, info.shape)
            if not isinstance(shape, list) or len(shape) != len(info.shape) or any(type(d) is not int or d <= 0 or d > 1_000_000 for d in shape):
                raise AnalysisError(f'Input {info.name} needs concrete positive dimensions. Supply --shapes with a shape matching {info.shape}.')
            if any(type(expected) is int and expected > 0 and expected != given for expected, given in zip(info.shape, shape)):
                raise AnalysisError(f'Input {info.name} shape {shape} conflicts with static dimensions {info.shape}.')
            total += math.prod(shape) * np.dtype(dtype).itemsize
            if total > MAX_INPUT_BYTES:
                raise AnalysisError('Synthetic inputs exceed the 256 MiB allocation limit.')
            used_shapes[info.name] = shape
            # Zeros keep synthetic integer indices in range. These inputs do not measure task accuracy.
            feed[info.name] = np.zeros(shape, dtype=dtype)
        warmup = 3
        for _ in range(warmup):
            session.run(None, feed)
        latencies = []
        with Telemetry(provider, device_id) as telemetry:
            for _ in range(iterations):
                start = time.perf_counter_ns()
                session.run(None, feed)
                latencies.append((time.perf_counter_ns() - start) / 1_000_000)
        trace_path = session.end_profiling()
        trace = json.loads(Path(trace_path).read_text())
        totals = defaultdict(lambda: {'totalMs': 0.0, 'calls': 0})
        for event in trace:
            args = event.get('args', {})
            actual_provider = args.get('provider')
            if event.get('cat') != 'Node' or not actual_provider or not isinstance(event.get('dur'), (int, float)):
                continue
            name = event.get('name', '').removesuffix('_kernel_time')
            key = (name, args.get('op_name', 'unknown'), actual_provider)
            totals[key]['totalMs'] += event['dur'] / 1000
            totals[key]['calls'] += 1
        ordered = sorted(latencies)
        mean = statistics.fmean(latencies)
        observed = sorted({key[2] for key in totals})
        cpu_fallback = provider != 'CPUExecutionProvider' and 'CPUExecutionProvider' in observed
        verified = provider in observed
        if cpu_fallback and not allow_cpu_fallback:
            raise AnalysisError('The runtime trace contains CPU operator execution despite the strict no-fallback policy; this benchmark is rejected.')
        notes = [
            'Synthetic all-zero inputs benchmark execution only; no model accuracy or task semantics are evaluated.',
            'Wall-clock latency includes runtime profiling overhead and output materialization. Three warmup runs are excluded from latency statistics.',
            'Per-operator trace totals include warmup and measured runs; optimized/fused operator names may differ from the original graph.',
            'Provider attribution comes from runtime trace events. CoreMLExecutionProvider identifies a delegated subgraph, not its internal CPU/GPU/Neural Engine placement.',
            f'CPU intra-op threads capped at {options.intra_op_num_threads}; CPU fallback is {"allowed" if allow_cpu_fallback else "disabled"} for accelerator execution.',
            'GPU timings are synchronous end-to-end session.run measurements, including host/device transfers and output copies; they are not isolated kernel times.',
        ]
        if not verified:
            notes.append(f'The trace does not confirm execution on {provider}. A configured provider is not evidence that it executed this model; missing trace events also prevent verification.')
        if cpu_fallback:
            notes.append('CPU execution was observed for this accelerator request. Review operator placement before attributing end-to-end latency to the selected GPU.')
        return {'provider': provider, 'deviceId': device_id, 'allowCpuFallback': allow_cpu_fallback, 'providerOptions': provider_options, 'placement': {'requestedProvider': provider, 'observedProviders': observed, 'cpuFallback': cpu_fallback, 'verified': verified}, 'iterations': iterations, 'warmup': warmup, 'latencyMs': {'mean': mean, 'median': statistics.median(latencies), 'p95': ordered[max(0, math.ceil(.95 * len(ordered)) - 1)], 'min': min(latencies), 'max': max(latencies)}, 'throughput': 1000 / mean if mean else 0, 'inputShapes': used_shapes, 'telemetry': telemetry.result, 'nodes': [{'name': name, 'opType': op, 'provider': actual, **stats} for (name, op, actual), stats in sorted(totals.items(), key=lambda item: item[1]['totalMs'], reverse=True)], 'notes': notes}
