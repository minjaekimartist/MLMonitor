"""Read TensorFlow protobufs without importing a graph or restoring a model."""
from __future__ import annotations

import importlib
from pathlib import Path

from .common import AnalysisError, MAX_MODEL_BYTES, dependency, node_template, product, report, tensor_bytes


def _shape(value):
    return [None] if value.unknown_rank else [d.size if d.size >= 0 else None for d in value.dim]


def analyze_tensorflow(path):
    path = Path(path)
    tf = dependency('tensorflow', 'tensorflow')
    # Registered OpDefs are schema metadata; querying them constructs no graph.
    try:
        op_registry = importlib.import_module('tensorflow.python.framework.op_def_registry')
    except ImportError:
        op_registry = None
    source = path / 'saved_model.pb' if path.is_dir() else path
    if not source.is_file():
        raise AnalysisError('A TensorFlow SavedModel directory must contain saved_model.pb.')
    if source.stat().st_size > MAX_MODEL_BYTES:
        raise AnalysisError('TensorFlow protobuf exceeds the 512 MiB inspection limit.')
    saved = source.name == 'saved_model.pb'
    signatures = {}
    warnings = ['TensorFlow protobuf metadata is parsed without importing an execution graph or restoring variables. Stored constants include buffers/shape values, not only trainable parameters.']
    try:
        if saved:
            module = importlib.import_module('tensorflow.core.protobuf.saved_model_pb2')
            container = module.SavedModel()
            container.ParseFromString(source.read_bytes())
            if not container.meta_graphs:
                raise AnalysisError('SavedModel contains no MetaGraphDef.')
            meta = next((m for m in container.meta_graphs if 'serve' in m.meta_info_def.tags), container.meta_graphs[0])
            graph = meta.graph_def
            signatures = dict(meta.signature_def)
            if len(container.meta_graphs) > 1:
                warnings.append('Multiple metagraph variants are present; only the serving variant (or first variant) is inspected.')
            warnings.append('SavedModel variable checkpoint payloads are not decoded. Parameter totals include embedded Const tensors only and can undercount learned weights.')
        else:
            module = importlib.import_module('tensorflow.core.framework.graph_pb2')
            graph = module.GraphDef()
            graph.ParseFromString(source.read_bytes())
        if not graph.node:
            raise AnalysisError('TensorFlow graph contains no top-level operations. Choose a GraphDef .pb or SavedModel directory.')
    except AnalysisError:
        raise
    except Exception as exc:
        raise AnalysisError(f'Unable to parse TensorFlow protobuf: {str(exc)[:300]}') from exc

    def dtype(enum):
        try:
            return tf.dtypes.as_dtype(enum).name
        except (TypeError, ValueError):
            return 'unknown'

    blocks = [('', graph.node)]
    if graph.library.function:
        blocks.extend((function.signature.name, function.node_def) for function in graph.library.function)
        warnings.append('Serialized function bodies are listed as separate graph components. Calls are not expanded, and totals include all listed functions, including initialization functions.')
    nodes, tensors, edges, weights = [], {}, [], []
    raw_records, ids, outputs_by_name = [], {}, {}
    for namespace, operations in blocks:
        for operation in operations:
            name = f'{namespace}/{operation.name}' if namespace else operation.name
            identifier = f'node-{len(raw_records)}'
            if name in ids:
                raise AnalysisError('TensorFlow graph has duplicate operation names within a graph component.')
            ids[name] = identifier
            raw_records.append((namespace, name, operation))
            attrs = operation.attr
            out_shapes = [_shape(s) for s in attrs['_output_shapes'].list.shape] if '_output_shapes' in attrs else []
            if not out_shapes and 'shape' in attrs:
                out_shapes = [_shape(attrs['shape'].shape)]
            if not out_shapes and operation.op == 'Const' and 'value' in attrs:
                out_shapes = [_shape(attrs['value'].tensor.tensor_shape)]
            enum = attrs['dtype'].type if 'dtype' in attrs else attrs['T'].type if 'T' in attrs else 0
            definition = op_registry.get(operation.op) if op_registry else None
            output_types = []
            if definition is not None:
                for argument in definition.output_arg:
                    if argument.type_list_attr:
                        output_types.extend(list(attrs[argument.type_list_attr].list.type) if argument.type_list_attr in attrs else [0])
                    else:
                        output_type = argument.type or (attrs[argument.type_attr].type if argument.type_attr in attrs else enum)
                        count = attrs[argument.number_attr].i if argument.number_attr and argument.number_attr in attrs else 1
                        if not 0 <= count <= 10000:
                            raise AnalysisError('TensorFlow operation output count exceeds inspection limits.')
                        output_types.extend([output_type] * count)
                out_shapes = (out_shapes + [[None]] * len(output_types))[:len(output_types)]
            else:
                if not out_shapes:
                    out_shapes = [[None]]
                output_types = [enum] * len(out_shapes)
                warnings.append('Unregistered/custom operations have incomplete output metadata; unavailable output signatures are shown as unknown.')
            outputs_by_name[name] = []
            for index, shape in enumerate(out_shapes):
                output_name = f'{name}:{index}'
                tensors[output_name] = {'name': output_name, 'shape': shape, 'dtype': dtype(output_types[index])}
                outputs_by_name[name].append(output_name)
    for namespace, name, operation in raw_records:
        attrs = operation.attr
        ins = []
        for value in operation.input:
            control = value.startswith('^')
            value = value.lstrip('^')
            if ':' not in value:
                value += ':0'
            ins.append((f'{namespace}/{value}' if namespace else value, control))
        outs = outputs_by_name[name]
        layer_weights = []
        if operation.op == 'Const' and 'value' in attrs:
            tensor = attrs['value'].tensor
            shape = _shape(tensor.tensor_shape)
            count = product(shape)
            size = tensor_bytes(shape, dtype(tensor.dtype))
            if size is None:
                warnings.append('String, resource, variant or unknown-size constants are excluded from numeric parameter/weight totals.')
            else:
                weight = {'name': outs[0], 'shape': shape, 'dtype': dtype(tensor.dtype), 'parameters': count or 0, 'bytes': size}
                layer_weights.append(weight)
                weights.append(weight)
        plain_attrs = {}
        for key in ('transpose_a', 'transpose_b', 'adj_x', 'adj_y', 'data_format', 'padding', 'strides', 'dilations', 'axis', 'epsilon'):
            if key not in attrs:
                continue
            value = attrs[key]
            field = value.WhichOneof('value')
            if field == 's':
                plain_attrs[key] = value.s.decode('utf-8', errors='replace')
            elif field == 'list':
                plain_attrs[key] = list(value.list.i)[:64]
            elif field in {'b', 'i', 'f'}:
                plain_attrs[key] = getattr(value, field)
        plain_attrs['tensorflow_op'] = operation.op
        if namespace:
            plain_attrs['function'] = namespace
        if operation.op in {'PartitionedCall', 'StatefulPartitionedCall'} and 'f' in attrs:
            plain_attrs['called_function'] = attrs['f'].func.name
        in_shapes = [tensors.get(value, {}).get('shape', [None]) for value, _ in ins]
        out_shapes = [tensors[value]['shape'] for value in outs]
        aliases = {'Const': 'Constant', 'Relu6': 'Relu6', 'AddV2': 'Add', 'BiasAdd': 'Add', 'FusedBatchNormV3': 'BatchNormalization', 'Conv2D': 'Conv', 'BatchMatMulV2': 'MatMul'}
        op = aliases.get(operation.op, operation.op)
        macs = None
        if operation.op == 'MatMul' and len(in_shapes) >= 2 and out_shapes:
            a = in_shapes[0]
            k = a[-2] if plain_attrs.get('transpose_a') and len(a) >= 2 else a[-1] if a else None
            count = product(out_shapes[0])
            if type(k) is int and count is not None:
                macs = count * k
        sizes = [tensor_bytes(tensors[value]['shape'], tensors[value]['dtype']) for value in outs]
        node = node_template(ids[name], name, op, [('^' if control else '') + value for value, control in ins], outs, in_shapes, out_shapes, layer_weights, plain_attrs, macs, sum(sizes) if all(s is not None for s in sizes) else None)
        if namespace:
            node['domain'] = namespace
        nodes.append(node)
        for value, control in ins:
            # FunctionDef uses node:output_arg:port bindings, while GraphDef
            # uses node:flat_port. Both identify the producer before ':';
            # retain the original binding instead of guessing output offsets.
            source_name = value.split(':', 1)[0]
            if source_name in ids:
                edges.append({'source': ids[source_name], 'target': ids[name], 'tensor': ('^' if control else '') + value})
    inputs = [tensors[f'{name}:0'] for namespace, name, operation in raw_records if not namespace and operation.op in {'Placeholder', 'PlaceholderWithDefault'}]
    outputs = []
    signature_key = 'serving_default' if 'serving_default' in signatures else next((key for key in sorted(signatures) if not key.startswith('__')), None)
    if signature_key:
        signature = signatures[signature_key]
        def info(value):
            return {'name': value.name, 'shape': _shape(value.tensor_shape), 'dtype': dtype(value.dtype)}
        inputs = [info(value) for _, value in sorted(signature.inputs.items())]
        outputs = [info(value) for _, value in sorted(signature.outputs.items())]
        warnings.append(f'Model IO is taken from signature {signature_key!r}; other signatures are not merged.')
    if not outputs:
        consumed = {value.lstrip('^') for node in nodes for value in node['inputs']}
        candidates = {f'{name}:{index}' for namespace, name, operation in raw_records if not namespace and operation.op != 'Const' for index in range(len(outputs_by_name[name]))}
        outputs = [value for key, value in tensors.items() if key not in consumed and key in candidates]
        warnings.append('GraphDef has no serving signature; terminal top-level tensors are shown as candidate outputs.')
    result = report(path, 'TensorFlow SavedModel' if saved else 'TensorFlow GraphDef', nodes, inputs, outputs, edges, list(dict.fromkeys(warnings)), weights, producer='TensorFlow', description='Static protobuf structure, signatures and embedded constants; no graph execution.')
    result['capabilities'].update(graphAvailable=True, reason='TensorFlow static protobuf inspection. Export ONNX for CUDA/ROCm execution-provider profiling.')
    return result
