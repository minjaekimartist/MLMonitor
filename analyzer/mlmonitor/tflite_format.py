"""Static FlatBuffer inspection; no interpreter or custom delegates are loaded."""
from __future__ import annotations

import math
import struct
from pathlib import Path

from .common import AnalysisError, MAX_MODEL_BYTES, dependency, node_template, product, report, tensor_bytes


def _decode(value):
    return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else str(value or '')


def _options(schema, operation, raw_op):
    classes = {
        'FULLY_CONNECTED': 'FullyConnectedOptions', 'CONV_2D': 'Conv2DOptions',
        'DEPTHWISE_CONV_2D': 'DepthwiseConv2DOptions', 'MAX_POOL_2D': 'Pool2DOptions',
        'AVERAGE_POOL_2D': 'Pool2DOptions', 'SOFTMAX': 'SoftmaxOptions',
        'ADD': 'AddOptions', 'MUL': 'MulOptions', 'CONCATENATION': 'ConcatenationOptions',
    }
    name = classes.get(raw_op)
    if not name or operation.BuiltinOptionsType() != getattr(schema.BuiltinOptions, name, -1):
        return {}
    table = operation.BuiltinOptions()
    if table is None:
        return {}
    options = getattr(schema, name)()
    options.Init(table.Bytes, table.Pos)
    attrs = {}
    for field in ('StrideW', 'StrideH', 'DilationWFactor', 'DilationHFactor', 'FilterWidth', 'FilterHeight', 'DepthMultiplier', 'KeepNumDims', 'AsymmetricQuantizeInputs', 'Beta', 'Axis'):
        method = getattr(options, field, None)
        if method is not None:
            attrs[field] = method()
    for field, enum in [('FusedActivationFunction', schema.ActivationFunctionType), ('Padding', schema.Padding)]:
        method = getattr(options, field, None)
        if method is not None:
            value = method()
            attrs[field] = next((key for key, item in vars(enum).items() if type(item) is int and item == value), str(value))
    return attrs


def analyze_tflite(path):
    path = Path(path)
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise AnalysisError('TFLite file exceeds the 512 MiB static inspection limit.')
    data = path.read_bytes()
    if len(data) < 8 or data[4:8] != b'TFL3':
        raise AnalysisError('Invalid TFLite file identifier; expected a TFL3 FlatBuffer.')
    schema = dependency('tflite', 'tflite')
    try:
        model = schema.Model.GetRootAsModel(data, 0)
        if model.Version() != 3:
            raise AnalysisError(f'Unsupported TFLite schema version {model.Version()}; expected version 3.')
        return _inspect(path, data, schema, model)
    except AnalysisError:
        raise
    except (ValueError, TypeError, IndexError, AttributeError, OverflowError, struct.error) as exc:
        raise AnalysisError(f'Malformed or unsupported TFLite FlatBuffer: {str(exc)[:240]}') from exc


def _inspect(path, data, schema, model):
    op_names = {value: name for name, value in vars(schema.BuiltinOperator).items() if type(value) is int}
    type_names = {value: name.lower() for name, value in vars(schema.TensorType).items() if type(value) is int}
    nodes, edges, weights, inputs, outputs = [], [], [], [], []
    seen_buffers = set()
    warnings = ['TFLite graph/quantization metadata is parsed without loading an interpreter, delegate or custom operator. Stored constants include nontrainable buffers.']
    if model.SubgraphsLength() > 1:
        warnings.append('All serialized subgraphs are listed as separate graph components. Only subgraph 0 supplies model IO; control-flow calls are not expanded.')
    for graph_index in range(model.SubgraphsLength()):
        graph = model.Subgraphs(graph_index)
        tensors, tensor_weights = {}, {}
        prefix = f'subgraph-{graph_index}/'
        for index in range(graph.TensorsLength()):
            tensor = graph.Tensors(index)
            dtype = type_names.get(tensor.Type(), f'type-{tensor.Type()}')
            shape = [int(tensor.ShapeSignature(i)) for i in range(tensor.ShapeSignatureLength())] if tensor.ShapeSignatureLength() else [int(tensor.Shape(i)) for i in range(tensor.ShapeLength())]
            shape = [value if value >= 0 else None for value in shape]
            if not shape and hasattr(tensor, 'HasRank') and not tensor.HasRank():
                shape = [None]
            name = prefix + (_decode(tensor.Name()) or f'tensor-{index}') + f'#{index}'
            tensors[index] = {'name': name, 'shape': shape, 'dtype': dtype}
            buffer_index = tensor.Buffer()
            if buffer_index >= model.BuffersLength():
                raise AnalysisError('TFLite tensor refers to an out-of-range buffer.')
            buffer = model.Buffers(buffer_index)
            size = buffer.DataLength()
            if hasattr(buffer, 'Size') and buffer.Size():
                offset, size = int(buffer.Offset()), int(buffer.Size())
                if offset < 0 or size < 0 or offset + size > len(data):
                    raise AnalysisError('TFLite appended buffer range exceeds the model file.')
            if hasattr(tensor, 'ExternalBuffer') and tensor.ExternalBuffer():
                warnings.append('External-file TFLite tensor buffers are not read and are excluded from weight totals.')
                continue
            if size and not tensor.IsVariable():
                logical_shape = [int(tensor.Shape(i)) for i in range(tensor.ShapeLength())]
                if any(dimension < 0 for dimension in logical_shape):
                    raise AnalysisError('TFLite stored tensor has an invalid negative physical dimension.')
                count = math.prod(logical_shape)
                weight = {'name': name, 'shape': logical_shape, 'dtype': dtype, 'parameters': count, 'bytes': int(size)}
                tensor_weights[index] = weight
                if buffer_index not in seen_buffers:
                    weights.append(weight)
                    seen_buffers.add(buffer_index)
        if graph_index == 0:
            for i in range(graph.InputsLength()):
                index = graph.Inputs(i)
                if index not in tensors:
                    raise AnalysisError('TFLite input refers to an invalid tensor.')
                inputs.append(tensors[index])
            for i in range(graph.OutputsLength()):
                index = graph.Outputs(i)
                if index not in tensors:
                    raise AnalysisError('TFLite output refers to an invalid tensor.')
                outputs.append(tensors[index])
        producers = {}
        for operation_index in range(graph.OperatorsLength()):
            operation = graph.Operators(operation_index)
            if operation.OpcodeIndex() >= model.OperatorCodesLength():
                raise AnalysisError('TFLite operator refers to an invalid opcode.')
            code = model.OperatorCodes(operation.OpcodeIndex())
            code_value = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
            raw_op = op_names.get(code_value, f'BUILTIN_{code_value}')
            if raw_op == 'CUSTOM':
                raw_op = f'CUSTOM:{_decode(code.CustomCode())}'
            in_indexes = [operation.Inputs(i) for i in range(operation.InputsLength()) if operation.Inputs(i) >= 0]
            out_indexes = [operation.Outputs(i) for i in range(operation.OutputsLength()) if operation.Outputs(i) >= 0]
            if any(index not in tensors for index in [*in_indexes, *out_indexes]):
                raise AnalysisError('TFLite operator refers to an out-of-range tensor.')
            attrs = {'tflite_op': raw_op, 'version': code.Version(), 'subgraph': graph_index, 'builtin_options_type': operation.BuiltinOptionsType()}
            attrs.update(_options(schema, operation, raw_op))
            quantization = {}
            for index in [*in_indexes, *out_indexes]:
                q = graph.Tensors(index).Quantization()
                if q and (q.ScaleLength() or q.ZeroPointLength()):
                    quantization[tensors[index]['name']] = {'scales': [float(q.Scale(i)) for i in range(min(64, q.ScaleLength()))], 'zeroPoints': [int(q.ZeroPoint(i)) for i in range(min(64, q.ZeroPointLength()))], 'axis': q.QuantizedDimension(), 'scaleCount': q.ScaleLength()}
            if quantization:
                attrs['quantization'] = quantization
            aliases = {'FULLY_CONNECTED': 'Gemm', 'CONV_2D': 'Conv', 'DEPTHWISE_CONV_2D': 'DepthwiseConv', 'RELU': 'Relu', 'SOFTMAX': 'Softmax', 'RESHAPE': 'Reshape', 'ADD': 'Add', 'MUL': 'Mul', 'MAX_POOL_2D': 'MaxPool', 'AVERAGE_POOL_2D': 'AveragePool', 'CONCATENATION': 'Concat', 'TRANSPOSE': 'Transpose', 'GATHER': 'Gather', 'LOGISTIC': 'Sigmoid', 'BATCH_MATMUL': 'MatMul'}
            op = aliases.get(raw_op, raw_op)
            in_shapes = [tensors[index]['shape'] for index in in_indexes]
            out_shapes = [tensors[index]['shape'] for index in out_indexes]
            macs = None
            if raw_op == 'FULLY_CONNECTED' and len(in_shapes) >= 2 and len(in_shapes[1]) == 2 and out_shapes:
                count = product(out_shapes[0])
                k = in_shapes[1][-1]
                if count is not None and type(k) is int:
                    macs = count * k
            elif raw_op == 'CONV_2D' and len(in_shapes) >= 2 and len(in_shapes[1]) == 4 and out_shapes:
                count, kernel = product(out_shapes[0]), product(in_shapes[1][1:])
                if count is not None and kernel is not None:
                    macs = count * kernel
            identifier = f'node-{len(nodes)}'
            sizes = [tensor_bytes(tensors[index]['shape'], tensors[index]['dtype']) for index in out_indexes]
            node = node_template(identifier, f'{prefix}{raw_op}_{operation_index}', op, [tensors[index]['name'] for index in in_indexes], [tensors[index]['name'] for index in out_indexes], in_shapes, out_shapes, [tensor_weights[index] for index in dict.fromkeys(in_indexes) if index in tensor_weights], attrs, macs, sum(sizes) if all(size is not None for size in sizes) else None)
            if attrs.get('FusedActivationFunction') not in {None, 'NONE'}:
                node['explanation']['detail'] += f" This serialized operation fuses the {attrs['FusedActivationFunction']} activation after its main computation."
            nodes.append(node)
            for index in in_indexes:
                if index in producers:
                    edges.append({'source': producers[index], 'target': identifier, 'tensor': tensors[index]['name']})
            for index in out_indexes:
                producers[index] = identifier
    warnings.append('Shared constant buffers are counted once in model totals. Packed/sparse tensor byte counts reflect stored buffers; parameter counts describe logical tensor shapes. Operator options are summarized, not fully decoded.')
    result = report(path, 'TFLite', nodes, inputs, outputs, edges, list(dict.fromkeys(warnings)), weights, producer='TensorFlow Lite', description=_decode(model.Description()))
    from .native_profiling import TFLITE_PROVIDER, tflite_runnable
    runnable = tflite_runnable()
    result['capabilities'].update(graphAvailable=True, profiling=runnable, profileProviders=[{'provider': TFLITE_PROVIDER, 'label': 'TFLite CPU interpreter'}] if runnable else [],
        reason='Static TFLite inspection. CPU interpreter latency can be benchmarked; per-operator timing and accelerator delegates are not available.' if runnable else 'Static TFLite inspection. Install tensorflow, ai-edge-litert or tflite-runtime, and numpy, to benchmark the CPU interpreter.')
    return result
