from __future__ import annotations

import importlib.util

import json
import math
import struct
from pathlib import Path

from .common import (AnalysisError, DTYPE_BITS, MAX_MODEL_BYTES, checked_path, dependency,
                     node_template, product, report, tensor_bytes)

MAX_HEADER = 16 * 1024 * 1024


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AnalysisError(f'Duplicate JSON header key: {key}')
        result[key] = value
    return result


def safetensors_header(path):
    size = path.stat().st_size
    with path.open('rb') as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise AnalysisError('Safetensors file is truncated before its header.')
        length = struct.unpack('<Q', raw)[0]
        if length < 2 or length > MAX_HEADER or length > size - 8:
            raise AnalysisError('Invalid safetensors header size (maximum supported: 16 MiB).')
        try:
            header = json.loads(stream.read(length), object_pairs_hook=_unique_json_object)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AnalysisError('Invalid safetensors JSON header.') from exc
    if not isinstance(header, dict):
        raise AnalysisError('Safetensors header must be an object.')
    regions = []
    weights = []
    for name, entry in header.items():
        if name == '__metadata__':
            continue
        if not isinstance(entry, dict):
            raise AnalysisError(f'Invalid tensor record: {name}')
        shape, dtype, offsets = entry.get('shape'), entry.get('dtype'), entry.get('data_offsets')
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise AnalysisError(f'Invalid tensor shape: {name}')
        if dtype not in DTYPE_BITS:
            raise AnalysisError(f'Unsupported safetensors dtype {dtype!r} in {name}.')
        expected = tensor_bytes(shape, dtype)
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            raise AnalysisError(f'Invalid data offsets: {name}')
        start, end = offsets
        if not 0 <= start <= end <= size - 8 - length or end - start != expected:
            raise AnalysisError(f'Tensor byte range or size is invalid: {name}')
        if start != end:
            regions.append((start, end))
        weights.append({'name': name, 'shape': shape, 'dtype': dtype, 'parameters': product(shape), 'bytes': expected})
    regions.sort()
    end = 0
    for start, stop in regions:
        if start != end:
            raise AnalysisError('Safetensors data contains overlapping ranges or gaps.')
        end = stop
    if end != size - 8 - length:
        raise AnalysisError('Safetensors file contains unreferenced or truncated tensor data.')
    return header, weights, 8 + length


def analyze_safetensors(path):
    header, weights, _ = safetensors_header(path)
    nodes = [node_template(f'tensor-{i}', w['name'], 'Parameter', outputs=[w['name']], output_shapes=[w['shape']], weights=[w]) for i, w in enumerate(weights)]
    return report(path, 'Safetensors', nodes, [], [], [], unique_weights=weights, can_neuron=bool(weights), description='Weight metadata read without loading tensor payloads. No computation graph is present.')


def onnx_dtype(onnx, value):
    try:
        name = onnx.TensorProto.DataType.Name(value).lower()
    except ValueError:
        return 'unknown'
    return {'float': 'float32', 'double': 'float64'}.get(name, name)


def onnx_shape(info):
    tt = info.type.tensor_type
    if not tt.HasField('shape'):
        return [None]
    return [d.dim_value if d.HasField('dim_value') else d.dim_param or None for d in tt.shape.dim]


def load_onnx(path):
    onnx = dependency('onnx', 'onnx')
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise AnalysisError('ONNX protobuf exceeds the 512 MiB inspection limit. Use ONNX external data for large weights.')
    model = onnx.load(str(path), load_external_data=False)
    def graph_tensors(graph):
        yield from graph.initializer
        for sparse in graph.sparse_initializer:
            yield sparse.values
            yield sparse.indices
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR:
                    yield attr.t
                elif attr.type == onnx.AttributeProto.TENSORS:
                    yield from attr.tensors
                elif attr.type == onnx.AttributeProto.GRAPH:
                    yield from graph_tensors(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for nested in attr.graphs:
                        yield from graph_tensors(nested)
    for tensor in graph_tensors(model.graph):
        for entry in tensor.external_data:
            if entry.key == 'location':
                location = Path(entry.value)
                target = (path.parent / location).resolve()
                if location.is_absolute() or not target.is_relative_to(path.parent.resolve()):
                    raise AnalysisError('ONNX external tensor data must stay within the model directory.')
    return onnx, model


def macs_for(op, input_shapes, output_shapes, attrs):
    if op in {'Conv', 'ConvTranspose'}:
        if op == 'ConvTranspose' or len(input_shapes) < 2 or not output_shapes:
            return None
        weights = input_shapes[1]
        count = product(output_shapes[0])
        kernel = product(weights[1:]) if len(weights) >= 3 else None
        return count * kernel if count is not None and kernel is not None else None
    if op in {'Gemm', 'MatMul'}:
        if len(input_shapes) < 2 or not input_shapes[0] or not output_shapes:
            return None
        a = input_shapes[0]
        if op == 'Gemm' and len(a) == 2:
            k = a[0] if attrs.get('transA', 0) else a[1]
        else:
            k = a[-1]
        count = product(output_shapes[0])
        return count * k if count is not None and type(k) is int else None
    if op in {'Relu', 'Sigmoid', 'Tanh', 'Softmax', 'Add', 'Sub', 'Mul', 'Div', 'Flatten', 'Reshape', 'Transpose', 'Identity', 'Constant', 'Concat', 'Gather', 'MaxPool', 'AveragePool', 'GlobalAveragePool', 'Shape', 'Cast', 'Squeeze', 'Unsqueeze', 'Dropout'}:
        return 0
    return None


def plain_attribute(onnx, attr):
    value = onnx.helper.get_attribute_value(attr)
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')[:4096]
    if isinstance(value, onnx.TensorProto):
        return {'dtype': onnx_dtype(onnx, value.data_type), 'shape': list(value.dims)}
    if isinstance(value, onnx.GraphProto):
        return {'subgraph': value.name, 'nodes': len(value.node)}
    if isinstance(value, (str, int, float)):
        return value if not isinstance(value, float) or math.isfinite(value) else str(value)
    if isinstance(value, (list, tuple)):
        return [x.decode('utf-8', errors='replace') if isinstance(x, bytes) else x if isinstance(x, (int, float, str)) else str(x)[:300] for x in value[:256]]
    return str(value)[:1024]


def analyze_onnx(path):
    onnx, model = load_onnx(path)
    warnings = []
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=False)
    except Exception as exc:
        inferred = model
        warnings.append(f'Shape inference could not complete: {str(exc)[:240]}')
    graph = inferred.graph
    tensors = {}
    for value in [*graph.input, *graph.value_info, *graph.output]:
        if value.type.HasField('tensor_type'):
            tensors[value.name] = {'name': value.name, 'shape': onnx_shape(value), 'dtype': onnx_dtype(onnx, value.type.tensor_type.elem_type)}
    weights = {}
    for tensor in graph.initializer:
        dtype = onnx_dtype(onnx, tensor.data_type)
        shape = list(tensor.dims)
        weight = {'name': tensor.name, 'shape': shape, 'dtype': dtype, 'parameters': product(shape), 'bytes': tensor_bytes(shape, dtype) or 0}
        weights[tensor.name] = weight
        tensors[tensor.name] = {k: weight[k] for k in ('name', 'shape', 'dtype')}
    nodes = []
    producers = {}
    edges = []
    for i, operation in enumerate(graph.node):
        identifier = f'node-{i}'
        attrs = {a.name: plain_attribute(onnx, a) for a in operation.attribute}
        in_shapes = [tensors.get(name, {}).get('shape', [None]) for name in operation.input]
        out_shapes = [tensors.get(name, {}).get('shape', [None]) for name in operation.output]
        out_sizes = [tensor_bytes(tensors[name]['shape'], tensors[name]['dtype']) if name in tensors else None for name in operation.output]
        n = node_template(identifier, operation.name or f'{operation.op_type}_{i}', operation.op_type, list(operation.input), list(operation.output), in_shapes, out_shapes, [weights[name] for name in dict.fromkeys(operation.input) if name in weights], attrs, macs_for(operation.op_type, in_shapes, out_shapes, attrs), sum(out_sizes) if all(s is not None for s in out_sizes) else None)
        n['domain'] = operation.domain
        nodes.append(n)
        for name in operation.input:
            if name in producers:
                edges.append({'source': producers[name], 'target': identifier, 'tensor': name})
        for name in operation.output:
            producers[name] = identifier
    if any(n.op_type in {'If', 'Loop', 'Scan'} for n in graph.node):
        warnings.append('Control-flow subgraphs are summarized as parent operators; nested operation costs are not included.')
    if graph.sparse_initializer:
        warnings.append('Sparse initializers are not included in parameter and weight-byte totals.')
    if any(n.op_type == 'Constant' for n in graph.node):
        warnings.append('Parameter totals include graph initializers only; Constant payloads are excluded.')
    return report(path, 'ONNX', nodes, [tensors[v.name] for v in graph.input if v.name not in weights and v.name in tensors], [tensors[v.name] for v in graph.output if v.name in tensors], edges, warnings, list(weights.values()), model.producer_name, model.doc_string, can_profile=True, can_neuron=any(n['opType'] in {'Gemm', 'MatMul', 'Conv'} and n['weights'] for n in nodes))


def coreml_feature(feature):
    kind = feature.type.WhichOneof('Type')
    if kind == 'multiArrayType':
        value = feature.type.multiArrayType
        dtype = {65568: 'float32', 65552: 'float16', 65600: 'float64', 131104: 'int32'}.get(value.dataType, str(value.dataType))
        return {'name': feature.name, 'shape': list(value.shape) or [None], 'dtype': dtype}
    if kind == 'imageType':
        value = feature.type.imageType
        return {'name': feature.name, 'shape': [1, 3, value.height or None, value.width or None], 'dtype': 'image'}
    return {'name': feature.name, 'shape': [None], 'dtype': kind or 'unknown'}


def _coreml_benchmarkable(feature):
    kind = feature.type.WhichOneof('Type')
    if kind == 'multiArrayType':
        return True
    image = feature.type.imageType
    return kind == 'imageType' and bool(image.width and image.height) and image.WhichOneof('SizeFlexibility') is None and importlib.util.find_spec('PIL') is not None


def analyze_coreml(path):
    ct = dependency('coremltools', 'coreml')
    # load_spec parses protobuf/package metadata without compiling or executing a model.
    spec = ct.utils.load_spec(str(path))
    kind = spec.WhichOneof('Type')
    inputs = [coreml_feature(v) for v in spec.description.input]
    outputs = [coreml_feature(v) for v in spec.description.output]
    nodes, edges, weights = [], [], []
    producers = {}
    warnings = ['Core ML static inspection does not predict CPU/GPU/Neural Engine placement. Use a native Core ML compute plan or Instruments for device attribution.']
    if kind in {'neuralNetwork', 'neuralNetworkClassifier', 'neuralNetworkRegressor'}:
        network = getattr(spec, kind)
        for i, layer in enumerate(network.layers):
            op = layer.WhichOneof('layer') or 'unknown'
            attrs = {}
            layer_weights = []
            message = getattr(layer, op)
            for field, value in message.ListFields():
                if field.message_type and field.message_type.name == 'WeightParams':
                    count = len(value.floatValue)
                    bytes_ = count * 4
                    if value.float16Value:
                        bytes_ = len(value.float16Value)
                        count = bytes_ // 2
                        dtype = 'float16'
                    elif value.rawValue:
                        bytes_ = len(value.rawValue)
                        count = 0
                        dtype = 'quantized'
                        warnings.append(f'{layer.name}.{field.name}: packed quantized parameter count is unavailable; byte count is exact.')
                    else:
                        dtype = 'float32'
                    w = {'name': f'{layer.name}.{field.name}', 'shape': [count] if count else [None], 'dtype': dtype, 'parameters': count, 'bytes': bytes_}
                    layer_weights.append(w)
                    weights.append(w)
                elif not field.message_type:
                    attrs[field.name] = list(value)[:64] if field.is_repeated else value
            identifier = f'node-{i}'
            aliases = {'convolution': 'Conv', 'innerProduct': 'Gemm', 'activation': 'Activation', 'pooling': 'Pooling', 'batchnorm': 'BatchNormalization', 'softmax': 'Softmax', 'reshape': 'Reshape', 'flatten': 'Flatten', 'add': 'Add', 'multiply': 'Mul'}
            n = node_template(identifier, layer.name or f'{op}_{i}', aliases.get(op, op), list(layer.input), list(layer.output), [[None] for _ in layer.input], [[None] for _ in layer.output], layer_weights, attrs)
            nodes.append(n)
            for name in layer.input:
                if name in producers:
                    edges.append({'source': producers[name], 'target': identifier, 'tensor': name})
            for name in layer.output:
                producers[name] = identifier
        warnings.append('Intermediate Core ML neural-network shapes are not inferred. MACs remain unknown where output dimensions are unavailable.')
    elif kind == 'mlProgram':
        warnings.append('ML Program external weight blobs and nested blocks are not decoded; parameter/weight totals are unavailable and shown as zero. Export ONNX for full weight analysis.')
        for function_name, function in spec.mlProgram.functions.items():
            # Select the newest available specialization; alternatives represent the same graph.
            if not function.block_specializations:
                continue
            key = sorted(function.block_specializations)[-1]
            block = function.block_specializations[key]
            for operation in block.operations:
                identifier = f'node-{len(nodes)}'
                ins = [arg.name for arglist in operation.inputs.values() for arg in arglist.arguments if arg.WhichOneof('binding') == 'name']
                outs = [v.name for v in operation.outputs]
                shapes = []
                for value in operation.outputs:
                    try:
                        shapes.append([d.constant.size if d.WhichOneof('dimension') == 'constant' else None for d in value.type.tensorType.dimensions])
                    except (AttributeError, ValueError):
                        shapes.append([None])
                name = outs[0] if outs else identifier
                n = node_template(identifier, name, operation.type, ins, outs, [[None] for _ in ins], shapes, attributes={'function': function_name, 'specialization': key})
                nodes.append(n)
                for tensor in ins:
                    if tensor in producers:
                        edges.append({'source': producers[tensor], 'target': identifier, 'tensor': tensor})
                for tensor in outs:
                    producers[tensor] = identifier
    else:
        warnings.append(f'Core ML model type {kind} is recognized but layer extraction is not yet supported.')
    result = report(path, 'Core ML', nodes, inputs, outputs, edges, list(dict.fromkeys(warnings)), weights, spec.description.metadata.author, spec.description.metadata.shortDescription)
    from .native_profiling import COREML_PROVIDERS, coreml_profiles_available
    runnable = coreml_profiles_available() and all(_coreml_benchmarkable(f) for f in spec.description.input)
    result['capabilities'].update(profiling=runnable, profileProviders=[{'provider': key, 'label': label} for key, (_, label) in COREML_PROVIDERS.items()] if runnable else [],
        reason='Core ML static inspection. Prediction latency can be benchmarked per requested compute-unit set on macOS; device placement is not observable.' if runnable else 'Core ML static inspection. Prediction benchmarks need macOS, coremltools and multi-array or fixed-size image inputs (the latter need Pillow).')
    return result


def analyze(value):
    path = checked_path(value)
    suffix = path.suffix.lower()
    if suffix == '.mlpackage':
        return analyze_coreml(path)
    if path.is_dir():
        if (path / 'saved_model.pb').is_file():
            from .tensorflow_format import analyze_tensorflow
            return analyze_tensorflow(path)
        if (path / 'config.json').is_file() and (path / 'model.weights.h5').is_file():
            from .keras_format import analyze_keras
            return analyze_keras(path)
        if (path / 'config.json').is_file() or any(path.glob('*.safetensors.index.json')):
            from .huggingface import analyze_huggingface
            return analyze_huggingface(path)
        raise AnalysisError('Unrecognized model directory. Choose a Hugging Face bundle, TensorFlow SavedModel, Keras model or .mlpackage.')
    if path.name == 'config.json' or path.name.endswith('.safetensors.index.json'):
        from .huggingface import analyze_huggingface
        return analyze_huggingface(path)
    if suffix == '.gguf':
        from .gguf_format import analyze_gguf
        return analyze_gguf(path)
    if suffix in {'.keras', '.h5', '.hdf5'}:
        from .keras_format import analyze_keras
        return analyze_keras(path)
    if suffix == '.tflite':
        from .tflite_format import analyze_tflite
        return analyze_tflite(path)
    if suffix == '.pb':
        from .tensorflow_format import analyze_tensorflow
        return analyze_tensorflow(path)
    if suffix == '.safetensors' and path.is_file():
        return analyze_safetensors(path)
    if suffix == '.onnx' and path.is_file():
        return analyze_onnx(path)
    if suffix in {'.pt', '.pth', '.bin'} and path.is_file():
        from .pytorch import analyze_pytorch
        return analyze_pytorch(path)
    if suffix in {'.mlmodel', '.mlpackage'}:
        return analyze_coreml(path)
    raise AnalysisError('Unsupported format. Choose ONNX, PyTorch state_dict, Hugging Face safetensors bundle, GGUF, Keras/HDF5, TensorFlow protobuf/SavedModel, TFLite, or Core ML. Export executable model objects to a supported format first.')
