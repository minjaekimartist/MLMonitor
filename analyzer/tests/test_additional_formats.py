import importlib.util
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from mlmonitor.common import AnalysisError
from mlmonitor.keras_format import analyze_keras
from mlmonitor.tensorflow_format import analyze_tensorflow
from mlmonitor.tflite_format import analyze_tflite


def keras_config():
    return {'class_name': 'Functional', 'config': {'name': 'branched', 'layers': [
        {'class_name': 'InputLayer', 'config': {'name': 'input', 'batch_shape': [1, 3], 'dtype': 'float32'}, 'inbound_nodes': []},
        {'class_name': 'Dense', 'config': {'name': 'dense', 'units': 2, 'activation': 'relu'}, 'inbound_nodes': [{'args': [{'class_name': '__keras_tensor__', 'config': {'keras_history': ['input', 0, 0]}}], 'kwargs': {}}]},
        {'class_name': 'Activation', 'config': {'name': 'probability', 'activation': 'softmax'}, 'inbound_nodes': [[['dense', 0, 0, {}]]]},
    ], 'input_layers': ['input', 0, 0], 'output_layers': ['probability', 0, 0]}}


class KerasConfigTests(unittest.TestCase):
    def test_configuration_without_deserializing_custom_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.keras'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('config.json', json.dumps(keras_config()))
            result = analyze_keras(path)
        self.assertEqual(len(result['edges']), 2)
        self.assertEqual(result['nodes'][1]['outputShapes'], [[1, 2]])
        self.assertEqual(result['summary']['estimatedMacs'], 6)
        self.assertEqual(result['inputs'][0]['shape'], [1, 3])
        self.assertEqual(result['outputs'][0]['name'], 'probability:0')
        self.assertFalse(result['capabilities']['profiling'])
        self.assertTrue(result['capabilities']['graphAvailable'])

    def test_duplicate_archive_configuration_rejected(self):
        import warnings
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.keras'
            with warnings.catch_warnings(), zipfile.ZipFile(path, 'w') as archive:
                warnings.simplefilter('ignore')
                archive.writestr('config.json', '{}')
                archive.writestr('config.json', '{}')
            with self.assertRaisesRegex(AnalysisError, 'one config.json'):
                analyze_keras(path)

    def test_tflite_invalid_identifier_rejected_before_dependency_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.tflite'
            path.write_bytes(b'not a flatbuffer')
            with self.assertRaisesRegex(AnalysisError, 'TFL3'):
                analyze_tflite(path)


@unittest.skipUnless(importlib.util.find_spec('h5py'), 'optional h5py not installed')
class KerasWeightsTests(unittest.TestCase):
    def test_hdf5_metadata_counts_and_links(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.h5'
            with h5py.File(path, 'w') as handle:
                handle.attrs['model_config'] = json.dumps(keras_config())
                handle.create_dataset('model_weights/dense/dense/kernel:0', shape=(3, 2), dtype='float32')
                handle.create_dataset('model_weights/dense/dense/bias:0', shape=(2,), dtype='float32')
                handle.create_dataset('optimizer_weights/ignored', shape=(50,), dtype='float32')
            result = analyze_keras(path)
            self.assertEqual(result['summary']['parameters'], 8)
            self.assertEqual(result['summary']['weightBytes'], 32)
            self.assertEqual(result['nodes'][1]['parameters'], 8)
            with h5py.File(path, 'a') as handle:
                handle['external'] = h5py.ExternalLink('outside.h5', 'weights')
            with self.assertRaisesRegex(AnalysisError, 'links'):
                analyze_keras(path)

    def test_weights_only_has_no_forward_graph(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.weights.h5'
            with h5py.File(path, 'w') as handle:
                handle.create_dataset('layers/dense/vars/0', shape=(3, 2), dtype='float16')
            result = analyze_keras(path)
        self.assertEqual(result['summary']['weightBytes'], 12)
        self.assertFalse(result['capabilities']['graphAvailable'])
        self.assertEqual(result['nodes'][0]['opType'], 'Parameter')

    def test_unzipped_keras_directory(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'config.json').write_text(json.dumps(keras_config()))
            with h5py.File(path / 'model.weights.h5', 'w') as handle:
                group = handle.create_group('layers/dense/vars')
                group.attrs['name'] = 'dense'
                group.create_dataset('0', shape=(3, 2), dtype='float32')
            result = analyze_keras(path)
        self.assertEqual(result['summary']['parameters'], 6)
        self.assertEqual(result['nodes'][1]['parameters'], 6)


def tflite_fixture(path):
    import flatbuffers
    import tflite as t
    builder = flatbuffers.Builder(2048)
    def ints(start, values):
        start(builder, len(values))
        for value in reversed(values):
            builder.PrependInt32(value)
        return builder.EndVector()
    def offsets(start, values):
        start(builder, len(values))
        for value in reversed(values):
            builder.PrependUOffsetTRelative(value)
        return builder.EndVector()
    def tensor(name, shape, buffer):
        name = builder.CreateString(name)
        shape = ints(t.TensorStartShapeVector, shape)
        t.TensorStart(builder)
        t.TensorAddName(builder, name)
        t.TensorAddShape(builder, shape)
        t.TensorAddType(builder, t.TensorType.FLOAT32)
        t.TensorAddBuffer(builder, buffer)
        t.TensorAddHasRank(builder, True)
        return t.TensorEnd(builder)
    buffers = []
    for payload in [b'', struct.pack('<6f', 1, 2, 3, 4, 5, 6), struct.pack('<2f', 0, 0)]:
        raw = builder.CreateByteVector(payload) if payload else None
        t.BufferStart(builder)
        if raw is not None:
            t.BufferAddData(builder, raw)
        buffers.append(t.BufferEnd(builder))
    tensors = [tensor('x', [1, 3], 0), tensor('w', [2, 3], 1), tensor('b', [2], 2), tensor('dense', [1, 2], 0), tensor('y', [1, 2], 0)]
    operations = []
    for opcode, ins, outs in [(0, [0, 1, 2], [3]), (1, [3], [4])]:
        input_vector = ints(t.OperatorStartInputsVector, ins)
        output_vector = ints(t.OperatorStartOutputsVector, outs)
        if opcode == 0:
            t.FullyConnectedOptionsStart(builder)
            t.FullyConnectedOptionsAddFusedActivationFunction(builder, t.ActivationFunctionType.RELU)
            options = t.FullyConnectedOptionsEnd(builder)
        t.OperatorStart(builder)
        t.OperatorAddOpcodeIndex(builder, opcode)
        t.OperatorAddInputs(builder, input_vector)
        t.OperatorAddOutputs(builder, output_vector)
        if opcode == 0:
            t.OperatorAddBuiltinOptionsType(builder, t.BuiltinOptions.FullyConnectedOptions)
            t.OperatorAddBuiltinOptions(builder, options)
        operations.append(t.OperatorEnd(builder))
    tensor_vector = offsets(t.SubGraphStartTensorsVector, tensors)
    operation_vector = offsets(t.SubGraphStartOperatorsVector, operations)
    input_vector = ints(t.SubGraphStartInputsVector, [0])
    output_vector = ints(t.SubGraphStartOutputsVector, [4])
    t.SubGraphStart(builder)
    t.SubGraphAddTensors(builder, tensor_vector)
    t.SubGraphAddOperators(builder, operation_vector)
    t.SubGraphAddInputs(builder, input_vector)
    t.SubGraphAddOutputs(builder, output_vector)
    subgraph = t.SubGraphEnd(builder)
    codes = []
    for code in [t.BuiltinOperator.FULLY_CONNECTED, t.BuiltinOperator.RELU]:
        t.OperatorCodeStart(builder)
        t.OperatorCodeAddBuiltinCode(builder, code)
        t.OperatorCodeAddDeprecatedBuiltinCode(builder, code)
        codes.append(t.OperatorCodeEnd(builder))
    buffer_vector = offsets(t.ModelStartBuffersVector, buffers)
    subgraph_vector = offsets(t.ModelStartSubgraphsVector, [subgraph])
    code_vector = offsets(t.ModelStartOperatorCodesVector, codes)
    t.ModelStart(builder)
    t.ModelAddVersion(builder, 3)
    t.ModelAddBuffers(builder, buffer_vector)
    t.ModelAddSubgraphs(builder, subgraph_vector)
    t.ModelAddOperatorCodes(builder, code_vector)
    builder.Finish(t.ModelEnd(builder), file_identifier=b'TFL3')
    path.write_bytes(bytes(builder.Output()))


@unittest.skipUnless(importlib.util.find_spec('tflite'), 'optional tflite schema not installed')
class TFLiteTests(unittest.TestCase):
    def test_flatbuffer_graph_weights_and_macs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'dense.tflite'
            tflite_fixture(path)
            result = analyze_tflite(path)
        self.assertEqual(result['summary']['parameters'], 8)
        self.assertEqual(result['summary']['weightBytes'], 32)
        self.assertEqual(result['summary']['estimatedMacs'], 6)
        self.assertEqual(len(result['edges']), 1)
        self.assertEqual(result['nodes'][0]['opType'], 'Gemm')
        self.assertEqual(result['nodes'][0]['attributes']['FusedActivationFunction'], 'RELU')
        self.assertEqual(result['outputs'][0]['shape'], [1, 2])


@unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'optional TensorFlow not installed')
class TensorFlowTests(unittest.TestCase):
    def _graph(self):
        import tensorflow as tf
        from tensorflow.core.framework import graph_pb2
        graph = graph_pb2.GraphDef()
        placeholder = graph.node.add(name='x', op='Placeholder')
        placeholder.attr['dtype'].type = tf.float32.as_datatype_enum
        placeholder.attr['shape'].shape.CopyFrom(tf.TensorShape([1, 3]).as_proto())
        weight = graph.node.add(name='w', op='Const')
        weight.attr['dtype'].type = tf.float32.as_datatype_enum
        weight.attr['value'].tensor.CopyFrom(tf.make_tensor_proto([[1., 2.], [3., 4.], [5., 6.]], dtype=tf.float32))
        dense = graph.node.add(name='scope/dense', op='MatMul', input=['x', 'w'])
        dense.attr['T'].type = tf.float32.as_datatype_enum
        dense.attr['_output_shapes'].list.shape.add().CopyFrom(tf.TensorShape([1, 2]).as_proto())
        graph.node.add(name='nothing', op='NoOp')
        return graph

    def test_graphdef_without_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pb'
            path.write_bytes(self._graph().SerializeToString())
            result = analyze_tensorflow(path)
        self.assertEqual(result['summary']['parameters'], 6)
        self.assertEqual(result['summary']['estimatedMacs'], 6)
        self.assertEqual(len(result['edges']), 2)
        self.assertEqual(result['outputs'][0]['name'], 'scope/dense:0')
        self.assertEqual(next(node for node in result['nodes'] if node['name'] == 'nothing')['outputs'], [])

    def test_savedmodel_signatures_are_metadata_only(self):
        import tensorflow as tf
        from tensorflow.core.protobuf import saved_model_pb2
        saved = saved_model_pb2.SavedModel(saved_model_schema_version=1)
        meta = saved.meta_graphs.add()
        meta.meta_info_def.tags.append('serve')
        meta.graph_def.CopyFrom(self._graph())
        signature = meta.signature_def['serving_default']
        for section, key, name, shape in [(signature.inputs, 'input', 'x:0', [1, 3]), (signature.outputs, 'output', 'scope/dense:0', [1, 2])]:
            section[key].name = name
            section[key].dtype = tf.float32.as_datatype_enum
            section[key].tensor_shape.CopyFrom(tf.TensorShape(shape).as_proto())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'saved_model.pb').write_bytes(saved.SerializeToString())
            result = analyze_tensorflow(path)
        self.assertEqual(result['model']['format'], 'TensorFlow SavedModel')
        self.assertEqual(result['outputs'][0]['shape'], [1, 2])
        self.assertTrue(any('variable checkpoint' in warning for warning in result['warnings']))

    def test_savedmodel_function_named_bindings_keep_real_edges(self):
        import tensorflow as tf
        from tensorflow.core.protobuf import saved_model_pb2
        saved = saved_model_pb2.SavedModel(saved_model_schema_version=1)
        meta = saved.meta_graphs.add()
        meta.graph_def.CopyFrom(self._graph())
        function = meta.graph_def.library.function.add()
        function.signature.name = 'serve_function'
        first = function.node_def.add(name='MatMul', op='MatMul', input=['x', 'w'])
        first.attr['T'].type = tf.float32.as_datatype_enum
        second = function.node_def.add(name='Relu', op='Relu', input=['MatMul:product:0'])
        second.attr['T'].type = tf.float32.as_datatype_enum
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'saved_model.pb').write_bytes(saved.SerializeToString())
            result = analyze_tensorflow(path)
        by_id = {node['id']: node for node in result['nodes']}
        self.assertTrue(any(by_id[edge['source']]['name'] == 'serve_function/MatMul' and by_id[edge['target']]['name'] == 'serve_function/Relu' for edge in result['edges']))
        self.assertTrue(any(edge['tensor'] == 'serve_function/MatMul:product:0' for edge in result['edges']))


if __name__ == '__main__':
    unittest.main()
