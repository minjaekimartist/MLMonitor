from __future__ import annotations

import importlib
import math
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path

MAX_MODEL_BYTES = 512 * 1024 * 1024
DTYPE_BITS = {
    'F64': 64, 'F32': 32, 'F16': 16, 'BF16': 16, 'F8_E4M3': 8, 'F8_E5M2': 8,
    'F8_E4M3FN': 8, 'F8_E4M3FNUZ': 8, 'F8_E5M2FNUZ': 8,
    'I64': 64, 'I32': 32, 'I16': 16, 'I8': 8, 'U64': 64, 'U32': 32,
    'U16': 16, 'U8': 8, 'BOOL': 8, 'float64': 64, 'float32': 32, 'float16': 16,
    'bfloat16': 16, 'int64': 64, 'int32': 32, 'int16': 16, 'int8': 8,
    'uint64': 64, 'uint32': 32, 'uint16': 16, 'uint8': 8, 'bool': 8,
    'float8e4m3fn': 8, 'float8e4m3fnuz': 8, 'float8e5m2': 8, 'float8e5m2fnuz': 8,
    'int4': 4, 'uint4': 4, 'complex64': 64, 'complex128': 128,
}


class AnalysisError(ValueError):
    pass


def dependency(name, extra):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise AnalysisError(f"Missing optional dependency '{name}'. Install it in the configured Python environment: python -m pip install 'mlmonitor-analyzer[{extra}]' (or from this checkout: python -m pip install './analyzer[{extra}]').") from exc


def product(shape):
    if any(type(d) is not int or d < 0 for d in shape):
        return None
    return math.prod(shape)


def tensor_bytes(shape, dtype):
    count = product(shape)
    bits = DTYPE_BITS.get(dtype)
    return (count * bits + 7) // 8 if count is not None and bits is not None else None


def file_size(path):
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink())


def checked_path(value):
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise AnalysisError(f"Model does not exist: {path}")
    return path


def hardware():
    cpu = platform.processor() or platform.machine()
    ram = None
    accelerators = []
    notes = ['Hardware discovery reports availability, not utilization or a guarantee that a model uses a device.']
    if platform.system() == 'Darwin':
        try:
            cpu = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True, timeout=3).strip()
            ram = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=3))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        if platform.machine() == 'arm64':
            accelerators = [
                {'name': 'Apple GPU / Metal', 'kind': 'GPU', 'available': True, 'detail': 'Apple silicon hardware detected; availability to a model depends on its runtime.'},
                {'name': 'Apple Neural Engine', 'kind': 'NPU', 'available': True, 'detail': 'Apple silicon hardware detected. Core ML decides placement; this is not per-layer execution evidence.'},
            ]
    elif platform.system() == 'Linux':
        try:
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                if line.startswith('model name'):
                    cpu = line.split(':', 1)[1].strip()
                    break
            for line in Path('/proc/meminfo').read_text().splitlines():
                if line.startswith('MemTotal:'):
                    ram = int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError):
            pass
    elif platform.system() == 'Windows':
        try:
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total', ctypes.c_ulonglong), ('available', ctypes.c_ulonglong), ('page_total', ctypes.c_ulonglong), ('page_available', ctypes.c_ulonglong), ('virtual_total', ctypes.c_ulonglong), ('virtual_available', ctypes.c_ulonglong), ('extended', ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                ram = status.total
        except (AttributeError, OSError):
            pass
    try:
        ort = importlib.import_module('onnxruntime')
        providers = ort.get_available_providers()
    except (ImportError, OSError):
        providers = []
        notes.append('Install the profile extra to discover ONNX Runtime execution providers and run benchmarks.')
    from .backends import backend_status, discover_devices
    devices = discover_devices()
    for device in devices:
        accelerators.append({'name': device['name'], 'kind': 'GPU', 'available': True, 'detail': f"Detected by {device['source']} ({device['backend']}). This does not establish model compatibility or operator placement."})
    notes.append('NVIDIA/AMD inventory uses read-only nvidia-smi, rocm-smi, or amd-smi queries when installed. Missing inventory is not proof that no GPU exists.')
    notes.append('Runtime device IDs follow CUDA/HIP/ROCR visibility settings and can differ from physical inventory indices. No live utilization counters are sampled.')
    return {'platform': platform.system(), 'architecture': platform.machine(), 'cpu': cpu, 'logicalCores': os.cpu_count() or 1, 'memoryBytes': ram, 'accelerators': accelerators, 'providers': providers, 'backends': backend_status(providers), 'devices': devices, 'notes': notes}


def explanation(op):
    known = {
        'Conv': ('Learns local spatial patterns by sliding shared filters across an input.', 'y[o] = bias[o] + Σ input × kernel[o]', 'An output channel is a learned filter. Its visual or semantic role requires representative input probes.'),
        'Gemm': ('Applies a learned affine transformation, combining inputs into output features.', 'Y = α A B + β C', 'Each output unit combines input features using one weight vector and an optional bias.'),
        'MatMul': ('Multiplies matrices, combining features along their shared dimension.', 'Y[..., i, j] = Σₖ A[..., i, k] B[..., k, j]', 'This can implement a dense layer or attention; connectivity alone does not establish its semantic role.'),
        'Relu': ('Keeps positive activations and clips negative values to zero.', 'y = max(0, x)', 'Introduces nonlinearity without learned parameters.'),
        'Sigmoid': ('Maps each value into the interval (0, 1).', 'y = 1 / (1 + exp(-x))', 'Values are probabilities only when the model was trained and calibrated for that interpretation.'),
        'Softmax': ('Normalizes values along one axis to positive values that sum to one.', 'yᵢ = exp(xᵢ) / Σⱼ exp(xⱼ)', 'Typically used for relative scores; it does not establish calibrated confidence.'),
        'BatchNormalization': ('Rescales activations using stored normalization statistics and learned scale and bias.', 'y = scale × (x − mean) / √(variance + ε) + bias', 'Inference uses stored statistics, which can often be folded into a neighboring affine layer.'),
        'LayerNormalization': ('Normalizes features within each input example.', 'y = scale × (x − mean(x)) / √(variance(x) + ε) + bias', 'Normalization axes determine which features interact.'),
        'Add': ('Adds tensors element by element, with broadcasting where allowed.', 'y = a + b', 'Often forms a residual connection or adds a bias; the surrounding graph determines its role.'),
        'Mul': ('Multiplies tensor values element by element.', 'y = a × b', 'Can implement scaling or gating; surrounding operations determine its role.'),
        'Reshape': ('Changes tensor dimensions while preserving the order of values.', 'y = reshape(x, shape)', 'It changes layout interpretation without learning features.'),
        'Flatten': ('Collapses selected dimensions into a two-dimensional tensor.', 'y = flatten(x)', 'Often bridges spatial feature maps and a dense classifier.'),
        'Transpose': ('Reorders tensor axes.', 'y = permute(x, axes)', 'This may require a memory copy at runtime, depending on optimization.'),
        'MaxPool': ('Keeps the largest activation in each local window.', 'y = max(window(x))', 'Reduces spatial resolution while retaining strong local responses.'),
        'AveragePool': ('Averages activations over each local window.', 'y = mean(window(x))', 'Reduces spatial resolution and smooths local responses.'),
        'GlobalAveragePool': ('Averages each channel over all spatial positions.', 'y[n, c] = mean(x[n, c, ...])', 'Turns spatial feature maps into per-channel summaries.'),
        'Gather': ('Selects entries from a tensor using indices.', 'y = data[indices]', 'Can implement embedding lookup; the meaning of an index comes from model metadata or its tokenizer.'),
        'Concat': ('Joins tensors along a specified axis.', 'y = concatenate(inputs, axis)', 'Preserves individual values while assembling feature groups.'),
        'Constant': ('Produces a fixed tensor embedded in the graph.', 'y = constant', 'Constants may encode weights, shapes, or numeric settings.'),
        'Identity': ('Passes an input through unchanged.', 'y = x', 'Can preserve names or graph boundaries.'),
        'Parameter': ('Stores a learned tensor without its computation graph.', 'No forward operation is present in this weights file.', 'Shape and names suggest a role but do not prove architecture or neuron semantics.'),
    }
    summary, formula, detail = known.get(op, (f'Executes the {op} operation defined by this model format.', 'See operator attributes and input/output shapes.', 'No specialized explanation is available for this operator.'))
    return {'summary': summary, 'formula': formula, 'detail': detail, 'limitation': 'A weight vector alone cannot establish a neuron’s real-world meaning; inspect activations on representative inputs.'}


def report(path, fmt, nodes, inputs, outputs, edges, warnings=None, unique_weights=None, producer='', description='', can_profile=False, can_neuron=False):
    weights = unique_weights if unique_weights is not None else [w for n in nodes for w in n.get('weights', [])]
    parameters = sum(w['parameters'] for w in weights)
    weight_bytes = sum(w['bytes'] for w in weights)
    known = [n['macs'] for n in nodes if n['macs'] is not None]
    unknown = sum(n['macs'] is None for n in nodes)
    activation_sizes = [n['activationBytes'] for n in nodes]
    warnings = list(warnings or [])
    if fmt not in {'Safetensors', 'PyTorch state_dict'}:
        warnings.append('Activation bytes sum node outputs; this is not peak runtime memory. Shared weights are counted once in model totals.')
    if unknown:
        warnings.append(f'MAC estimate is partial: {unknown} operation(s) have unsupported costs or unresolved shapes. Non-MAC arithmetic is excluded; one MAC is one multiply-accumulate (often counted as two FLOPs).')
    insights = []
    if nodes:
        largest = max(nodes, key=lambda n: n['weightBytes'])
        if largest['weightBytes']:
            insights.append({'severity': 'info', 'title': 'Largest weight allocation', 'detail': f"{largest['name']} references {largest['weightBytes']:,} bytes of weights. Shared tensors may be referenced by several layers."})
        if known and sum(known):
            costly = max(nodes, key=lambda n: n['macs'] or 0)
            insights.append({'severity': 'info', 'title': 'Compute concentration', 'detail': f"{costly['name']} accounts for {(costly['macs'] or 0) / sum(known):.0%} of the known MAC estimate. Runtime placement and fusion can change latency."})
    if fmt == 'Safetensors':
        insights.append({'severity': 'warning', 'title': 'Weights only', 'detail': 'This file contains tensors, not an executable graph. Export ONNX or Core ML to inspect connectivity and compute costs.'})
    host = hardware()
    profile_available = bool(can_profile and host['providers'])
    reason = 'Install a CPU, CUDA or AMD ONNX Runtime build to enable profiling.' if can_profile and not profile_available else 'Runtime execution supports ONNX; unit inspection supports dense/conv layers with constant weights.' if fmt == 'ONNX' else 'This weights-only artifact has no executable forward graph. Export ONNX for connectivity and profiling.' if fmt in {'Safetensors', 'PyTorch state_dict'} else 'This format supports static inspection. Export ONNX to profile on an installed execution provider.'
    return {
        'schemaVersion': '1.0',
        'model': {'name': path.name, 'format': fmt, 'path': str(path), 'fileSizeBytes': file_size(path) if path.exists() else 0, 'producer': producer, 'description': description},
        'summary': {'parameters': parameters, 'weightBytes': weight_bytes, 'nodeCount': len(nodes), 'estimatedMacs': sum(known) if known else None, 'activationBytes': sum(s for s in activation_sizes if s is not None) if activation_sizes and all(s is not None for s in activation_sizes) else None, 'dtypes': sorted(set(w['dtype'] for w in weights) | {t['dtype'] for t in inputs}), 'opCounts': dict(Counter(n['opType'] for n in nodes))},
        'inputs': inputs, 'outputs': outputs, 'nodes': nodes, 'edges': edges, 'warnings': warnings, 'insights': insights,
        'hardware': host, 'capabilities': {'profiling': profile_available, 'neuronInspection': can_neuron, 'reason': reason, 'graphAvailable': fmt not in {'Safetensors', 'PyTorch state_dict'}},
    }


def node_template(identifier, name, op, inputs=None, outputs=None, input_shapes=None, output_shapes=None, weights=None, attributes=None, macs=None, activation=None):
    weights = weights or []
    return {'id': identifier, 'name': name, 'opType': op, 'inputs': inputs or [], 'outputs': outputs or [], 'inputShapes': input_shapes or [], 'outputShapes': output_shapes or [], 'parameters': sum(w['parameters'] for w in weights), 'weightBytes': sum(w['bytes'] for w in weights), 'macs': macs, 'activationBytes': activation, 'attributes': attributes or {}, 'explanation': explanation(op), 'weights': weights}
