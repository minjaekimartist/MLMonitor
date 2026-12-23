from __future__ import annotations

import math
import os
import statistics
import struct

from .common import AnalysisError, checked_path, dependency
from .formats import load_onnx, safetensors_header

MAX_NEURON_WEIGHTS = 1_000_000


def summarize(values):
    values = [float(v) for v in values]
    if not values:
        raise AnalysisError('Selected unit has no weights.')
    if len(values) > MAX_NEURON_WEIGHTS:
        raise AnalysisError('Selected unit exceeds the 1,000,000-weight inspection limit.')
    if not all(math.isfinite(v) for v in values):
        raise AnalysisError('Selected unit contains NaN or infinity; finite weight statistics are unavailable.')
    stride = max(1, len(values) // 64)
    return {'count': len(values), 'min': min(values), 'max': max(values), 'mean': statistics.fmean(values), 'std': statistics.pstdev(values), 'nonzero': sum(v != 0 for v in values), 'sample': values[::stride][:64]}


def neuron_result(node_id, index, values, bias=None, label='Output unit', formula='z = Σᵢ wᵢ xᵢ + b', notes=None):
    result = {'nodeId': node_id, 'index': index, 'label': f'{label} {index}', 'formula': formula, 'interpretation': 'These are the coefficients used by this unit. Its semantic role cannot be determined from weights alone. Probe activations with representative inputs to test a hypothesis.', 'weights': summarize(values), 'notes': notes or []}
    if bias is not None:
        result['bias'] = float(bias)
    return result


def _index(value):
    if not isinstance(value, str) or '-' not in value:
        raise AnalysisError('Invalid layer identifier.')
    try:
        return int(value.rsplit('-', 1)[1])
    except ValueError as exc:
        raise AnalysisError('Invalid layer identifier.') from exc


def safetensors_neuron(path, node_id, index):
    header, weights, base = safetensors_header(path)
    pos = _index(node_id)
    if not 0 <= pos < len(weights):
        raise AnalysisError('Selected tensor does not exist.')
    weight = weights[pos]
    shape = weight['shape']
    rows = shape[0] if shape else 1
    if not 0 <= index < rows:
        raise AnalysisError(f'Unit index must be between 0 and {rows - 1}.')
    count = math.prod(shape[1:]) if shape else 1
    if count > MAX_NEURON_WEIGHTS:
        raise AnalysisError('Selected row exceeds the 1,000,000-weight inspection limit.')
    formats = {'F64': 'd', 'F32': 'f', 'F16': 'e', 'I64': 'q', 'I32': 'i', 'I16': 'h', 'I8': 'b', 'U64': 'Q', 'U32': 'I', 'U16': 'H', 'U8': 'B', 'BOOL': '?', 'BF16': 'H'}
    fmt = formats.get(weight['dtype'])
    if fmt is None:
        raise AnalysisError(f"Numeric inspection is not available for {weight['dtype']}; metadata remains available.")
    item_size = struct.calcsize('<' + fmt)
    with path.open('rb') as stream:
        stream.seek(base + header[weight['name']]['data_offsets'][0] + index * count * item_size)
        raw = stream.read(count * item_size)
    values = [v[0] for v in struct.iter_unpack('<' + fmt, raw)]
    if weight['dtype'] == 'BF16':
        values = [struct.unpack('<f', struct.pack('<I', int(v) << 16))[0] for v in values]
    return neuron_result(node_id, index, values, label='Tensor row', formula='row = weights[index, ...]', notes=['This weights-only artifact does not specify which tensor axis represents an output neuron. A row is shown along the first axis; no forward computation is inferred.'])


def _external_view(onnx, tensor, base_dir):
    """Memory-map an ONNX external-data tensor so only the touched rows are read. None if not external."""
    if tensor.data_location != onnx.TensorProto.EXTERNAL:
        return None
    np = dependency('numpy', 'onnx')
    entries = {e.key: e.value for e in tensor.external_data}
    dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type))
    if dtype.kind not in 'fiu' or 'location' not in entries:
        return None
    file = (base_dir / entries['location']).resolve()
    if base_dir.resolve() not in file.parents:  # load_onnx validates this too; keep the view self-contained.
        raise AnalysisError('External data must stay inside the model directory.')
    offset = int(entries.get('offset', 0))
    count = math.prod(tensor.dims)
    if offset < 0 or offset + count * dtype.itemsize > file.stat().st_size:
        raise AnalysisError('External data file is shorter than the tensor requires.')
    return np.memmap(file, dtype=dtype, mode='r', offset=offset, shape=tuple(tensor.dims))


_HAS_PREAD = hasattr(os, 'pread')


def _column(array, index):
    """One column of a memory-mapped matrix via pread: one element per row, no page-cache mapping.

    Slicing a mapped column touches a page per row and Linux fault-around maps neighbours too, so resident
    memory approaches the whole tensor. Plain arrays are sliced directly.
    """
    np = dependency('numpy', 'onnx')
    if not (isinstance(array, np.memmap) and array.ndim == 2 and array.flags.c_contiguous):
        return array[:, index]
    rows, cols = array.shape
    size = array.itemsize
    out = np.empty(rows, dtype=array.dtype)
    with open(array.filename, 'rb', buffering=0) as handle:
        read_at = _reader(handle)
        for row in range(rows):
            data = read_at(size, array.offset + (row * cols + index) * size)
            if len(data) != size:
                raise AnalysisError('External data file ended before the selected column.')
            out[row] = np.frombuffer(data, dtype=array.dtype)[0]
    return out


def _reader(handle):
    """read(size, offset) over an unbuffered file: os.pread where it exists (POSIX), seek+read on Windows."""
    if _HAS_PREAD:
        fd = handle.fileno()
        return lambda size, offset: os.pread(fd, size, offset)

    def read_at(size, offset):
        handle.seek(offset)
        return handle.read(size)
    return read_at


def _raw_view(onnx, tensor):
    """Zero-copy view of raw_data already held by the parsed model; avoids to_array's full copy."""
    if tensor.data_location == onnx.TensorProto.EXTERNAL or not tensor.raw_data:
        return None
    np = dependency('numpy', 'onnx')
    dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type))
    if dtype.kind not in 'fiu' or len(tensor.raw_data) != math.prod(tensor.dims) * dtype.itemsize:
        return None
    return np.frombuffer(tensor.raw_data, dtype=dtype.newbyteorder('<')).reshape(tuple(tensor.dims))


def onnx_neuron(path, node_id, index):
    onnx, model = load_onnx(path)
    pos = _index(node_id)
    if not 0 <= pos < len(model.graph.node):
        raise AnalysisError('Selected layer does not exist.')
    node = model.graph.node[pos]
    initializers = {w.name: w for w in model.graph.initializer}
    if node.op_type not in {'Gemm', 'MatMul', 'Conv'} or len(node.input) < 2 or node.input[1] not in initializers:
        raise AnalysisError('Unit inspection supports Conv, Gemm, and MatMul with a constant second input.')
    tensor = initializers[node.input[1]]
    dims = list(tensor.dims)
    array = _external_view(onnx, tensor, path.parent)
    if array is None:
        array = _raw_view(onnx, tensor)
    if array is None:
        if math.prod(dims) > 64_000_000:
            raise AnalysisError('This tensor is stored in a typed field rather than raw bytes and exceeds the 64-million-element conversion limit. Re-save the model with raw tensor data or as ONNX external data to inspect single units.')
        array = onnx.numpy_helper.to_array(tensor, base_dir=str(path.parent))
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    if node.op_type == 'Conv':
        if array.ndim < 3:
            raise AnalysisError('Convolution weight shape is invalid.')
        if not 0 <= index < array.shape[0]:
            raise AnalysisError(f'Output channel index must be between 0 and {array.shape[0] - 1}.')
        values = array[index].reshape(-1)
        label, formula = 'Output channel', 'y[channel] = Σ input patch × kernel[channel] + bias[channel]'
    else:
        if array.ndim != 2:
            raise AnalysisError('Unit inspection currently supports rank-2 dense weight matrices.')
        transposed = bool(attrs.get('transB', 0)) if node.op_type == 'Gemm' else False
        rows = array.shape[0] if transposed else array.shape[1]
        if not 0 <= index < rows:
            raise AnalysisError(f'Output unit index must be between 0 and {rows - 1}.')
        values = array[index, :] if transposed else _column(array, index)
        label, formula = 'Output unit', 'z = α Σᵢ wᵢ xᵢ + β b'
    bias = None
    notes = ['Weight values are raw coefficients. Gemm alpha/beta scaling is described in the layer attributes.', 'Statistics describe one output unit/channel; they are not activation statistics or feature attribution.']
    if len(node.input) > 2 and node.input[2] in initializers:
        b = onnx.numpy_helper.to_array(initializers[node.input[2]], base_dir=str(path.parent)).reshape(-1)
        if b.size == 1:
            bias = b[0]
        elif index < b.size:
            bias = b[index]
    return neuron_result(node_id, index, values, bias, label, formula, notes)


def inspect(value, node_id, index):
    if index < 0:
        raise AnalysisError('Unit index must be nonnegative.')
    if value == '__demo__':
        if node_id not in {'node-0', 'node-2'}:
            raise AnalysisError('Choose a dense layer in the demo.')
        count, rows = (784, 128) if node_id == 'node-0' else (128, 10)
        if index >= rows:
            raise AnalysisError(f'Unit index must be between 0 and {rows - 1}.')
        values = [math.sin((i + 1) * (index + 1)) * 0.08 for i in range(count)]
        return neuron_result(node_id, index, values, math.cos(index) * 0.01, notes=['Demonstration coefficients are generated deterministically, not trained weights or measured activations.'])
    path = checked_path(value)
    if path.is_dir() or path.name == 'config.json' or path.name.endswith('.safetensors.index.json'):
        from .huggingface import inspect_huggingface
        return inspect_huggingface(path, node_id, index)
    if path.suffix.lower() == '.safetensors':
        return safetensors_neuron(path, node_id, index)
    if path.suffix.lower() == '.onnx':
        return onnx_neuron(path, node_id, index)
    if path.suffix.lower() in {'.pt', '.pth', '.bin'}:
        from .pytorch import pytorch_neuron
        return pytorch_neuron(path, node_id, index)
    raise AnalysisError('Unit inspection supports ONNX dense/conv layers, PyTorch state dicts, and safetensors rows.')
