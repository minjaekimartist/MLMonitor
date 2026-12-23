"""Native benchmarks for formats ONNX Runtime cannot execute: TFLite and Core ML.

Both run the model with synthetic all-zero inputs. Neither exposes per-operator device
placement through these APIs, so reports carry no placement claim and no operator rows.
"""
from __future__ import annotations

import math
import os
import platform
import re
import statistics
import time
from importlib.util import find_spec

from .common import AnalysisError, dependency
from .telemetry import Telemetry

MAX_INPUT_BYTES = 256 * 1024 * 1024
WARMUP = 3
TFLITE_PROVIDER = 'TFLiteInterpreter'
COREML_PROVIDERS = {
    'CoreML:CPU_ONLY': ('CPU_ONLY', 'Core ML · CPU only'),
    'CoreML:CPU_AND_GPU': ('CPU_AND_GPU', 'Core ML · CPU + GPU'),
    'CoreML:CPU_AND_NE': ('CPU_AND_NE', 'Core ML · CPU + Neural Engine'),
    'CoreML:ALL': ('ALL', 'Core ML · all compute units'),
}


def _stats(latencies):
    ordered = sorted(latencies)
    mean = statistics.fmean(latencies)
    return {'mean': mean, 'median': statistics.median(latencies), 'p95': ordered[max(0, math.ceil(.95 * len(ordered)) - 1)], 'min': min(latencies), 'max': max(latencies)}, (1000 / mean if mean else 0)


def _timed(run, iterations):
    for _ in range(WARMUP):
        run()
    latencies = []
    with Telemetry() as telemetry:
        for _ in range(iterations):
            start = time.perf_counter_ns()
            run()
            latencies.append((time.perf_counter_ns() - start) / 1_000_000)
    return latencies, telemetry.result


def _concrete(name, declared, given):
    shape = given if given is not None else declared
    if not isinstance(shape, list) or any(type(d) is not int or d <= 0 or d > 1_000_000 for d in shape):
        raise AnalysisError(f'Input {name} needs concrete positive dimensions. Supply --shapes with a shape for {declared}.')
    if len(shape) != len(declared) or any(type(e) is int and e > 0 and e != g for e, g in zip(declared, shape)):
        raise AnalysisError(f'Input {name} shape {shape} conflicts with declared dimensions {declared}.')
    return shape


def tflite_runnable():
    """Cheap availability check; avoids importing TensorFlow during static analysis."""
    def has(name):
        try:
            return find_spec(name) is not None
        except (ImportError, ValueError):
            return False
    return has('numpy') and any(has(name) for name in ('ai_edge_litert', 'tflite_runtime', 'tensorflow'))


def tflite_interpreter_class():
    for module, attr in (('ai_edge_litert.interpreter', 'Interpreter'), ('tflite_runtime.interpreter', 'Interpreter')):
        try:
            return getattr(__import__(module, fromlist=[attr]), attr)
        except ImportError:
            continue
    try:
        return dependency('tensorflow', 'tensorflow').lite.Interpreter
    except AnalysisError as exc:
        raise AnalysisError('TFLite profiling needs ai-edge-litert, tflite-runtime, or tensorflow in the analyzer environment.') from exc


def profile_tflite(path, iterations, shapes, provider):
    if provider != TFLITE_PROVIDER:
        raise AnalysisError(f'TFLite models are benchmarked with {TFLITE_PROVIDER}.')
    np = dependency('numpy', 'profile')
    interpreter = tflite_interpreter_class()(model_path=str(path), num_threads=min(8, os.cpu_count() or 1))
    details = interpreter.get_input_details()
    # The static report names tensors "subgraph-0/<name>#<index>"; accept that form and the runtime's own name.
    label = {d['index']: f"subgraph-0/{d['name']}#{d['index']}" for d in details}
    by_key = {}
    for key, value in shapes.items():
        match = re.fullmatch(r'subgraph-0/.*#(\d+)', key)
        found = next((d for d in details if d['name'] == key or (match and d['index'] == int(match.group(1)))), None)
        if found is None:
            raise AnalysisError(f'Unknown input shape names: {key}')
        by_key[found['index']] = value
    used, total = {}, 0
    for detail in details:
        signature = [int(d) for d in detail.get('shape_signature', detail['shape'])]
        declared = [d if d > 0 else None for d in signature]
        shape = used[label[detail['index']]] = _concrete(label[detail['index']], declared, by_key.get(detail['index']))
        if shape != [int(d) for d in detail['shape']]:
            interpreter.resize_tensor_input(detail['index'], shape, strict=False)
    interpreter.allocate_tensors()
    feed = []
    for detail in interpreter.get_input_details():
        total += math.prod(detail['shape']) * np.dtype(detail['dtype']).itemsize
        if total > MAX_INPUT_BYTES:
            raise AnalysisError('Synthetic inputs exceed the 256 MiB allocation limit.')
        feed.append((detail['index'], np.zeros(detail['shape'], dtype=detail['dtype'])))

    def run():
        for index, value in feed:
            interpreter.set_tensor(index, value)
        interpreter.invoke()
        for out in interpreter.get_output_details():
            interpreter.get_tensor(out['index'])
    latencies, telemetry = _timed(run, iterations)
    latency, throughput = _stats(latencies)
    return {'provider': provider, 'iterations': iterations, 'warmup': WARMUP, 'latencyMs': latency, 'throughput': throughput, 'inputShapes': used, 'telemetry': telemetry, 'nodes': [], 'notes': [
        'Synthetic all-zero inputs benchmark execution only; no model accuracy is evaluated.',
        'Latency is wall-clock time of set_tensor, invoke and output copies on the CPU interpreter with default kernels. Three warmup runs are excluded.',
        'The TFLite Python API does not expose per-operator timings or accelerator delegates, so this report has no operator breakdown and makes no placement claim.',
    ]}


def coreml_profiles_available():
    if platform.system() != 'Darwin':
        return False
    try:
        import coremltools as ct
    except Exception:
        return False
    return hasattr(ct, 'ComputeUnit') and hasattr(ct, 'models')


def _pillow():
    try:
        from PIL import Image
    except ImportError as exc:
        raise AnalysisError('Core ML image inputs need Pillow in the analyzer environment (python -m pip install Pillow).') from exc
    return Image


def profile_coreml(path, iterations, shapes, provider):
    if provider not in COREML_PROVIDERS:
        raise AnalysisError('Choose one of: ' + ', '.join(COREML_PROVIDERS))
    if platform.system() != 'Darwin':
        raise AnalysisError('Core ML predictions are only available on macOS.')
    ct = dependency('coremltools', 'coreml')
    np = dependency('numpy', 'profile')
    units = getattr(ct.ComputeUnit, COREML_PROVIDERS[provider][0])
    spec = ct.utils.load_spec(str(path))
    unknown = set(shapes) - {f.name for f in spec.description.input}
    if unknown:
        raise AnalysisError(f'Unknown input shape names: {", ".join(sorted(unknown))}')
    dtypes = {65568: np.float32, 65552: np.float16, 65600: np.float64, 131104: np.int32}
    feed, used, total = {}, {}, 0
    for feature in spec.description.input:
        kind = feature.type.WhichOneof('Type')
        if kind == 'imageType':
            image = feature.type.imageType
            if not image.width or not image.height or image.WhichOneof('SizeFlexibility') is not None:
                raise AnalysisError(f'Input {feature.name} accepts flexible image sizes; only fixed-size image inputs are benchmarked.')
            Image = _pillow()
            space = type(image).ColorSpace.Name(image.colorSpace)
            mode = {'GRAYSCALE': 'L', 'RGB': 'RGB', 'BGR': 'RGB'}.get(space)  # all-zero pixels, so channel order is irrelevant
            if mode is None:
                raise AnalysisError(f'Unsupported image color space {space} for {feature.name}.')
            total += image.width * image.height * len(mode)
            if total > MAX_INPUT_BYTES:
                raise AnalysisError('Synthetic inputs exceed the 256 MiB allocation limit.')
            used[feature.name] = [image.height, image.width]
            feed[feature.name] = Image.new(mode, (image.width, image.height))
            continue
        if kind != 'multiArrayType':
            raise AnalysisError(f'Input {feature.name} is a {kind} feature; only multi-array and fixed-size image inputs are benchmarked.')
        array = feature.type.multiArrayType
        dtype = dtypes.get(array.dataType)
        if dtype is None:
            raise AnalysisError(f'Unsupported Core ML input data type {array.dataType} for {feature.name}.')
        declared = list(array.shape) or [None]
        used[feature.name] = _concrete(feature.name, declared, shapes.get(feature.name))
        total += math.prod(used[feature.name]) * np.dtype(dtype).itemsize
        if total > MAX_INPUT_BYTES:
            raise AnalysisError('Synthetic inputs exceed the 256 MiB allocation limit.')
        feed[feature.name] = np.zeros(used[feature.name], dtype=dtype)
    try:
        model = ct.models.MLModel(str(path), compute_units=units)
    except Exception as exc:
        raise AnalysisError(f'Core ML could not load this model for {provider}: {str(exc)[:600]}') from exc
    try:
        latencies, telemetry = _timed(lambda: model.predict(feed), iterations)
        latency, throughput = _stats(latencies)
    except Exception as exc:
        raise AnalysisError(f'Core ML prediction failed: {str(exc)[:600]}') from exc
    return {'provider': provider, 'iterations': iterations, 'warmup': WARMUP, 'latencyMs': latency, 'throughput': throughput, 'inputShapes': used, 'telemetry': telemetry, 'nodes': [], 'notes': [
        'Synthetic all-zero inputs (black images for image features) benchmark execution only; no model accuracy is evaluated.',
        f'Requested compute units: {COREML_PROVIDERS[provider][0]}. Core ML decides placement at load time; this is a request, not evidence of where operations ran.',
        'Latency is wall-clock time of MLModel.predict, including Python marshalling of inputs and outputs. Three warmup runs are excluded; the first load/compile cost is excluded.',
        'No operator breakdown or hardware counters are available through this API; use Xcode Instruments or a Core ML compute plan for device attribution.',
    ]}
