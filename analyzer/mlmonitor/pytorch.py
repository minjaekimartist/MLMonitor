from __future__ import annotations

import math
import zipfile
from collections.abc import Mapping

from .common import AnalysisError, MAX_MODEL_BYTES, dependency, node_template, report


def load_state_dict(path):
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise AnalysisError('PyTorch checkpoint exceeds the 512 MiB inspection limit. Export safetensors for metadata-only inspection of larger weights.')
    # torch.load otherwise auto-dispatches TorchScript archives to torch.jit.load.
    if not zipfile.is_zipfile(path):
        raise AnalysisError('Legacy non-ZIP PyTorch checkpoints are unsupported. Re-save a plain state_dict with a current PyTorch version, or export safetensors.')
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if any(n.endswith('/constants.pkl') or '/code/' in n or n == 'constants.pkl' for n in names):
                raise AnalysisError('TorchScript archives are not loaded. Export ONNX for graph inspection or save a plain state_dict.')
            if sum(item.file_size for item in archive.infolist()) > 1024 * 1024 * 1024:
                raise AnalysisError('Checkpoint expanded payload exceeds the 1 GiB limit.')
    torch = dependency('torch', 'pytorch')
    try:
        value = torch.load(str(path), map_location='cpu', weights_only=True)
    except TypeError as exc:
        raise AnalysisError('This PyTorch version does not support weights_only=True. Upgrade PyTorch; unsafe deserialization is never used.') from exc
    except Exception as exc:
        raise AnalysisError(f'Could not read a plain PyTorch state_dict with weights_only=True. Export a state_dict or safetensors; custom objects and TorchScript are not supported. Detail: {str(exc)[:600]}') from exc
    if isinstance(value, Mapping):
        for key in ('state_dict', 'model_state_dict'):
            if key in value and isinstance(value[key], Mapping):
                value = value[key]
                break
    if not isinstance(value, Mapping):
        raise AnalysisError('Expected a state_dict mapping tensor names to tensors, optionally under state_dict/model_state_dict.')
    tensors = {}
    for key, tensor in value.items():
        if isinstance(key, str) and isinstance(tensor, torch.Tensor):
            if tensor.layout != torch.strided or tensor.is_quantized:
                raise AnalysisError(f'Sparse or quantized PyTorch tensor {key} is unsupported; export safetensors or ONNX.')
            tensors[key] = tensor.detach()
    if not tensors:
        raise AnalysisError('Checkpoint contains no supported named tensors.')
    return tensors


def analyze_pytorch(path):
    tensors = load_state_dict(path)
    weights = [{'name': name, 'shape': list(value.shape), 'dtype': str(value.dtype).removeprefix('torch.'), 'parameters': value.numel(), 'bytes': value.numel() * value.element_size()} for name, value in tensors.items()]
    nodes = [node_template(f'tensor-{i}', w['name'], 'Parameter', outputs=[w['name']], output_shapes=[w['shape']], weights=[w]) for i, w in enumerate(weights)]
    return report(path, 'PyTorch state_dict', nodes, [], [], [], ['Checkpoint loaded on CPU with weights_only=True; no forward graph or model code was loaded.', 'A state_dict includes parameters and buffers. Counts are stored tensor elements, not a guaranteed count of trainable parameters.', 'Weight tensors that share storage are counted by tensor name; checkpoint storage allocation may differ. Export ONNX to inspect connectivity and compute costs.'], weights, can_neuron=True, description='Named tensors from a restricted PyTorch state_dict. Export ONNX to inspect operations and execution providers.')


def pytorch_neuron(path, node_id, index):
    from .neurons import MAX_NEURON_WEIGHTS, _index, neuron_result
    tensors = load_state_dict(path)
    pos = _index(node_id)
    if not 0 <= pos < len(tensors):
        raise AnalysisError('Selected tensor does not exist.')
    name, tensor = list(tensors.items())[pos]
    rows = tensor.shape[0] if tensor.ndim else 1
    if not 0 <= index < rows:
        raise AnalysisError(f'Row index must be between 0 and {rows - 1}.')
    selected = tensor[index] if tensor.ndim else tensor
    if selected.numel() > MAX_NEURON_WEIGHTS:
        raise AnalysisError('Selected row exceeds the 1,000,000-weight inspection limit.')
    if selected.is_complex():
        raise AnalysisError('Numeric unit inspection currently supports real-valued tensors.')
    values = selected.to(dtype=dependency('torch', 'pytorch').float64).reshape(-1).tolist()
    return neuron_result(node_id, index, values, label='Tensor row', formula='row = weights[index, ...]', notes=[f'Tensor: {name}', 'A checkpoint does not specify the forward operation. Row selection uses the first tensor axis, which is not guaranteed to represent output neurons.'])
