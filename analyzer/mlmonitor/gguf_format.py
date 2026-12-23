"""GGUF tensor inspection through llama.cpp's maintained, memory-mapped reader."""
from __future__ import annotations

import math
import struct
from collections import Counter
from pathlib import Path

from .common import AnalysisError, checked_path, dependency, node_template, report

MAX_TENSORS = 1_000_000
MAX_METADATA_FIELDS = 100_000


def _preflight(path):
    with path.open('rb') as stream:
        header = stream.read(24)
    if len(header) < 24 or header[:4] != b'GGUF':
        raise AnalysisError('Invalid or truncated GGUF header.')
    endian = '<' if struct.unpack('<I', header[4:8])[0] in {2, 3} else '>'
    version, tensors, fields = struct.unpack(endian + 'IQQ', header[4:])
    if version not in {2, 3}:
        raise AnalysisError(f'Unsupported GGUF version {version}; versions 2 and 3 are supported.')
    if tensors > MAX_TENSORS or fields > MAX_METADATA_FIELDS:
        raise AnalysisError('GGUF metadata exceeds the inspection limit (1,000,000 tensors / 100,000 fields).')
    return version


def _scalar(field):
    # Do not materialize vocabulary/merges/chat templates or arbitrary metadata arrays.
    if field is None or not field.types or field.types[0].name == 'ARRAY':
        return None
    if field.types[0].name == 'STRING':
        raw = field.parts[-1]
        return raw[:2048].tobytes().decode('utf-8', errors='replace')
    value = field.contents()
    if isinstance(value, (str, int, float, bool)):
        return value if not isinstance(value, float) or math.isfinite(value) else str(value)
    return str(value)[:256]


def analyze_gguf(value):
    path = checked_path(value)
    if not path.is_file():
        raise AnalysisError('Select a GGUF model file.')
    version = _preflight(path)
    gguf = dependency('gguf', 'gguf')
    try:
        reader = gguf.GGUFReader(str(path), mode='r')
    except Exception as exc:
        raise AnalysisError(f'Unable to inspect GGUF metadata: {str(exc)[:500]}') from exc
    architecture = _scalar(reader.get_field('general.architecture')) or 'unknown'
    wanted = ['general.architecture', 'general.name', 'general.file_type', 'general.quantization_version', 'general.alignment', 'split.no', 'split.count', 'split.tensors.count']
    wanted.extend(f'{architecture}.{suffix}' for suffix in ('context_length', 'embedding_length', 'block_count', 'feed_forward_length', 'attention.head_count', 'attention.head_count_kv', 'rope.dimension_count', 'expert_count', 'expert_used_count'))
    metadata = {key: scalar for key in wanted if (scalar := _scalar(reader.get_field(key))) is not None}
    nodes, weights, ranges, names = [], [], [], set()
    size = path.stat().st_size
    try:
        for i, tensor in enumerate(reader.tensors):
            if tensor.name in names:
                raise AnalysisError(f'Duplicate GGUF tensor: {tensor.name}')
            names.add(tensor.name)
            # GGUF dimensions are listed in ggml order (fastest-changing axis first).
            dimensions = [int(d) for d in tensor.shape]
            count, byte_count = int(tensor.n_elements), int(tensor.n_bytes)
            offset = int(tensor.data_offset)
            if count != math.prod(dimensions) or any(d <= 0 for d in dimensions):
                raise AnalysisError(f'Invalid GGUF tensor dimensions: {tensor.name}')
            if offset < reader.data_offset or byte_count < 0 or offset + byte_count > size:
                raise AnalysisError(f'Truncated or invalid GGUF tensor storage: {tensor.name}')
            ranges.append((offset, offset + byte_count))
            dtype = tensor.tensor_type.name
            weight = {'name': tensor.name, 'shape': dimensions, 'dtype': dtype, 'parameters': count, 'bytes': byte_count}
            weights.append(weight)
            attrs = {'quantization': dtype, 'storageBytes': byte_count, 'dimensionOrder': 'GGUF / ggml: fastest-changing dimension first'}
            if i == 0:
                attrs['model_metadata'] = metadata
            nodes.append(node_template(f'tensor-{i}', tensor.name, 'Parameter', outputs=[tensor.name], output_shapes=[dimensions], weights=[weight], attributes=attrs))
        last = int(reader.data_offset)
        for start, stop in sorted(ranges):
            if start < last:
                raise AnalysisError('GGUF tensor storage ranges overlap.')
            last = stop
        warnings = [
            'GGUF stores tensor data and architecture metadata, not a recovered operation graph. No layer connectivity or MAC estimate is inferred from tensor names.',
            'Quantized storage bytes include block scales and packed data as reported by the GGUF reader. Parameter counts are logical stored tensor elements, not active inference parameters.',
            'Tensor shapes use GGUF / ggml dimension order (fastest-changing axis first); they may appear reversed relative to framework array shapes.',
            'GGUF inspection memory-maps the file without dequantizing or running it. Runtime profiling currently requires an ONNX export and an installed execution provider.',
        ]
        if isinstance(metadata.get('split.count'), int) and metadata['split.count'] > 1:
            warnings.append(f"This is one of {metadata['split.count']} GGUF split files. Totals include only the selected file, not the complete model.")
        result = report(path, 'GGUF', nodes, [], [], [], warnings, weights, producer='GGUF / ggml', description=f'GGUF v{version}; architecture {architecture}; tensor metadata and quantized storage inspection.')
        result['model']['metadata'] = {'version': version, **metadata}
        result['capabilities'].update(graphAvailable=False, profiling=False, neuronInspection=False, reason='GGUF tensor metadata is available. Quantized neuron decoding and native llama.cpp profiling are not implemented; use ONNX for execution profiling.')
        result['warnings'] = [w for w in result['warnings'] if not w.startswith('Activation bytes sum') and not w.startswith('MAC estimate is partial')]
        quantizations = Counter(w['dtype'] for w in weights)
        result['insights'].insert(0, {'severity': 'info', 'title': 'GGUF architecture and quantization', 'detail': f'Architecture: {architecture}. Tensor formats: ' + ', '.join(f'{key}: {count}' for key, count in sorted(quantizations.items()))})
        return result
    finally:
        # All returned values are ordinary Python data; release the memory map promptly.
        del reader
