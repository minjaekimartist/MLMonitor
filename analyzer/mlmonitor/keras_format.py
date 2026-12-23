"""Inspect Keras configuration and HDF5 metadata without deserializing layers."""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

from .common import AnalysisError, MAX_MODEL_BYTES, dependency, node_template, product, report, tensor_bytes

MAX_CONFIG = 16 * 1024 * 1024


def _json(raw):
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8')
    if len(raw) > MAX_CONFIG:
        raise AnalysisError('Keras configuration exceeds the 16 MiB limit.')
    try:
        value = json.loads(raw)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise AnalysisError('Invalid Keras JSON configuration.') from exc
    if not isinstance(value, dict):
        raise AnalysisError('Keras configuration must be a JSON object.')
    return value


def _h5_metadata(source):
    h5py = dependency('h5py', 'keras')
    weights, owners, config = [], {}, None
    seen = set()
    with h5py.File(source, 'r') as handle:
        if 'model_config' in handle.attrs:
            config = _json(handle.attrs['model_config'])

        def walk(group, prefix='', owner=None):
            if len(seen) > 100000:
                raise AnalysisError('HDF5 object count exceeds the 100,000-object inspection limit.')
            address = h5py.h5o.get_info(group.id).addr
            if address in seen:
                return
            seen.add(address)
            if 'name' in group.attrs:
                candidate = group.attrs['name']
                if isinstance(candidate, bytes):
                    candidate = candidate.decode('utf-8', errors='replace')
                if isinstance(candidate, str):
                    owner = candidate
            for key in group.keys():
                link = group.get(key, getlink=True)
                if not isinstance(link, h5py.HardLink):
                    raise AnalysisError('HDF5 soft/external links are not followed during model inspection.')
                obj = group[key]
                name = f'{prefix}/{key}'.lstrip('/')
                if name.split('/')[0] in {'optimizer', 'optimizer_weights'}:
                    continue
                if isinstance(obj, h5py.Group):
                    walk(obj, name, owner)
                elif isinstance(obj, h5py.Dataset):
                    addr = h5py.h5o.get_info(obj.id).addr
                    if addr in seen:
                        continue
                    seen.add(addr)
                    if obj.is_virtual or obj.external:
                        raise AnalysisError('Virtual or externally stored HDF5 datasets are unsupported.')
                    if obj.dtype.kind not in 'biufc':
                        continue
                    shape = list(obj.shape)
                    item = {'name': name, 'shape': shape, 'dtype': obj.dtype.name, 'parameters': math.prod(shape), 'bytes': math.prod(shape) * obj.dtype.itemsize}
                    weights.append(item)
                    owners[name] = owner
        walk(handle)
    return config, weights, owners


def _references(value):
    """Read both Keras 2 inbound tuples and Keras 3 keras_history tensors."""
    refs = []
    if isinstance(value, dict):
        history = value.get('keras_history')
        if isinstance(history, list) and len(history) >= 3 and isinstance(history[0], str):
            refs.append((history[0], history[1], history[2]))
        else:
            for child in value.values():
                refs.extend(_references(child))
    elif isinstance(value, list):
        if len(value) >= 3 and isinstance(value[0], str) and type(value[1]) is int and type(value[2]) is int:
            refs.append((value[0], value[1], value[2]))
        else:
            for child in value:
                refs.extend(_references(child))
    return list(dict.fromkeys(refs))


def _dtype(config):
    dtype = config.get('dtype', 'float32')
    if isinstance(dtype, dict):
        dtype = dtype.get('config', {}).get('name', 'float32')
    return dtype if isinstance(dtype, str) else 'unknown'


def _shape(value):
    if not isinstance(value, (list, tuple)):
        return [None]
    return [d if type(d) is int and d >= 0 else None for d in value]


def _output_shape(kind, config, ins):
    if kind == 'InputLayer':
        return _shape(config.get('batch_shape', config.get('batch_input_shape', [None])))
    first = ins[0] if ins else [None]
    if kind == 'Dense' and first and type(config.get('units')) is int:
        return first[:-1] + [config['units']]
    if kind == 'Embedding' and type(config.get('output_dim')) is int:
        return first + [config['output_dim']]
    if kind == 'Flatten' and len(first) > 1:
        return [first[0], product(first[1:])]
    if kind in {'Activation', 'ReLU', 'LeakyReLU', 'ELU', 'Softmax', 'Dropout', 'BatchNormalization', 'LayerNormalization', 'Add', 'Multiply'}:
        return first
    return [None]


def analyze_keras(path):
    path = Path(path)
    config, weights, owners, warnings = None, [], {}, []
    if path.is_dir():
        config_path, weights_path = path / 'config.json', path / 'model.weights.h5'
        if not config_path.is_file() or not weights_path.is_file():
            raise AnalysisError('An unzipped Keras directory must contain config.json and model.weights.h5.')
        if not config_path.resolve().is_relative_to(path.resolve()) or not weights_path.resolve().is_relative_to(path.resolve()):
            raise AnalysisError('Keras configuration and weights must stay within the model directory.')
        if config_path.stat().st_size > MAX_CONFIG or weights_path.stat().st_size > MAX_MODEL_BYTES:
            raise AnalysisError('Keras configuration or weights exceed inspection size limits.')
        config = _json(config_path.read_bytes())
        _, weights, owners = _h5_metadata(weights_path)
    elif path.suffix.lower() == '.keras':
        if not zipfile.is_zipfile(path):
            raise AnalysisError('Expected a Keras v3 ZIP archive. Legacy HDF5 models should use .h5/.hdf5.')
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if names.count('config.json') != 1:
                raise AnalysisError('Keras archive must contain one config.json.')
            if archive.getinfo('config.json').file_size > MAX_CONFIG:
                raise AnalysisError('Keras configuration exceeds the 16 MiB limit.')
            config = _json(archive.read('config.json'))
            if 'model.weights.h5' in names:
                info = archive.getinfo('model.weights.h5')
                if names.count('model.weights.h5') != 1 or info.file_size > MAX_MODEL_BYTES:
                    raise AnalysisError('Keras weights exceed the 512 MiB inspection limit or are duplicated.')
                try:
                    with tempfile.TemporaryFile() as temporary, archive.open(info) as stream:
                        shutil.copyfileobj(stream, temporary)
                        temporary.seek(0)
                        _, weights, owners = _h5_metadata(temporary)
                except AnalysisError as exc:
                    if "Missing optional dependency 'h5py'" not in str(exc):
                        raise
                    warnings.append('h5py is not installed: architecture was read, but stored parameter totals are unavailable and shown as zero. Install the keras extra for weight metadata.')
            else:
                warnings.append('No model.weights.h5 is stored in this archive; parameter totals are unavailable and shown as zero.')
    else:
        if path.stat().st_size > MAX_MODEL_BYTES:
            raise AnalysisError('Keras HDF5 file exceeds the 512 MiB inspection limit.')
        config, weights, owners = _h5_metadata(path)
    top = config.get('config', {}) if config else {}
    layers = top.get('layers', []) if isinstance(top, dict) else top if isinstance(top, list) else []
    kind = config.get('class_name', '') if config else ''
    graph_available = bool(layers and kind in {'Sequential', 'Functional', 'Model'})
    if not graph_available:
        nodes = [node_template(f'tensor-{i}', w['name'], 'Parameter', outputs=[w['name']], output_shapes=[w['shape']], weights=[w]) for i, w in enumerate(weights)]
        result = report(path, 'Keras weights', nodes, [], [], [], ['No supported forward graph is stored. Custom model classes are not deserialized.', *warnings], weights)
        result['capabilities'].update(graphAvailable=False, reason='Weights/configuration inspection only. Export ONNX to profile this model.')
        return result
    names = [str(layer.get('name') or layer.get('config', {}).get('name') or f'layer_{i}') for i, layer in enumerate(layers)]
    if len(set(names)) != len(names):
        raise AnalysisError('Keras layer names must be unique for static connectivity inspection.')
    identifiers = {name: f'node-{i}' for i, name in enumerate(names)}
    assigned, nodes, edges, tensors, inputs = set(), [], [], {}, []
    aliases = {'Dense': 'Gemm', 'ReLU': 'Relu', 'Multiply': 'Mul', 'Conv2D': 'Conv', 'Conv1D': 'Conv', 'Conv3D': 'Conv', 'MaxPooling2D': 'MaxPool', 'AveragePooling2D': 'AveragePool', 'GlobalAveragePooling2D': 'GlobalAveragePool'}
    for i, (name, layer) in enumerate(zip(names, layers)):
        lc = layer.get('config', {})
        layer_kind = layer.get('class_name', 'CustomLayer')
        refs = _references(layer.get('inbound_nodes', []))
        if kind == 'Sequential' and i > 0:
            refs = [(names[i - 1], 0, 0)]
        if len(layer.get('inbound_nodes', [])) > 1:
            warnings.append(f'{name}: repeated calls to this shared layer are aggregated; call-specific tensor indices are retained in inputs.')
        ins = [f'{source}:{tensor_index}' for source, _, tensor_index in refs]
        in_shapes = [tensors.get(tensor, {}).get('shape', [None]) for tensor in ins]
        if not in_shapes and 'input_shape' in layer.get('build_config', {}):
            in_shapes = [_shape(layer['build_config']['input_shape'])]
        out_shape = _output_shape(layer_kind, lc, in_shapes)
        tensor_name = f'{name}:0'
        dtype = _dtype(lc)
        tensors[tensor_name] = {'name': tensor_name, 'shape': out_shape, 'dtype': dtype}
        layer_weights = []
        for w in weights:
            segments = w['name'].split('/')
            if owners.get(w['name']) == name or name in segments:
                layer_weights.append(w)
                assigned.add(w['name'])
        attrs = {k: v for k, v in lc.items() if k in {'activation', 'units', 'use_bias', 'filters', 'kernel_size', 'strides', 'padding', 'axis', 'data_format', 'rate', 'epsilon', 'input_dim', 'output_dim'}}
        attrs['keras_class'] = layer_kind
        macs = None
        if layer_kind == 'Dense' and in_shapes:
            output_count = product(out_shape)
            input_features = in_shapes[0][-1] if in_shapes[0] else None
            if output_count is not None and type(input_features) is int:
                macs = output_count * input_features
        op = aliases.get(layer_kind, layer_kind)
        if layer_kind == 'Activation':
            op = {'relu': 'Relu', 'sigmoid': 'Sigmoid', 'softmax': 'Softmax', 'tanh': 'Tanh'}.get(lc.get('activation'), op)
        node = node_template(identifiers[name], name, op, ins, [tensor_name], in_shapes, [out_shape], layer_weights, attrs, macs, tensor_bytes(out_shape, dtype))
        if layer_kind == 'Dense' and isinstance(lc.get('activation'), str) and lc['activation'] != 'linear':
            node['explanation']['detail'] += f" The serialized layer applies the {lc['activation']} activation after its affine transformation."
        nodes.append(node)
        for source, _, tensor_index in refs:
            if source in identifiers:
                edges.append({'source': identifiers[source], 'target': identifiers[name], 'tensor': f'{source}:{tensor_index}'})
            else:
                warnings.append(f'{name}: inbound layer {source!r} is not present in the serialized configuration.')
        if layer_kind == 'InputLayer':
            inputs.append(tensors[tensor_name])
    unmatched = [w for w in weights if w['name'] not in assigned]
    if unmatched:
        warnings.append(f'{len(unmatched)} stored weight tensor(s) could not be mapped to a configured layer; included in model totals and listed separately.')
        for w in unmatched:
            nodes.append(node_template(f'tensor-{len(nodes)}', w['name'], 'Parameter', outputs=[w['name']], output_shapes=[w['shape']], weights=[w]))
    output_refs = _references(top.get('output_layers', [])) if isinstance(top, dict) else []
    output_names = [f'{name}:{index}' for name, _, index in output_refs] or [f'{names[-1]}:0']
    outputs = [tensors.get(name, {'name': name, 'shape': [None], 'dtype': 'unknown'}) for name in output_names]
    warnings.append('Keras configuration is inspected without constructing layers or running custom code. Nested/custom layers and nonzero output indices can have unresolved shapes; fused activations remain layer attributes.')
    result = report(path, 'Keras', nodes, inputs, outputs, edges, list(dict.fromkeys(warnings)), weights, description='Serialized Keras layer configuration and stored HDF5 tensor metadata.')
    result['capabilities'].update(graphAvailable=True, reason='Static Keras inspection. Export ONNX for execution-provider profiling.')
    return result
