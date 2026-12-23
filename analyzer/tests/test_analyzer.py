import contextlib
import importlib.util
import io
import json
import math
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from mlmonitor.__main__ import main
from mlmonitor.common import AnalysisError, product
from mlmonitor.demo import demo
from mlmonitor.formats import analyze, safetensors_header
from mlmonitor.neurons import inspect


def write_safetensors(path, tensors):
    offset, payload, header = 0, bytearray(), {}
    for name, (shape, values) in tensors.items():
        raw = struct.pack('<' + 'f' * len(values), *values)
        header[name] = {'dtype': 'F32', 'shape': shape, 'data_offsets': [offset, offset + len(raw)]}
        offset += len(raw)
        payload.extend(raw)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + payload)


class BaseTests(unittest.TestCase):
    def test_demo_totals_and_edges(self):
        result = demo()
        self.assertEqual(result['summary']['parameters'], 101770)
        self.assertEqual(result['summary']['estimatedMacs'], 101632)
        self.assertEqual(len(result['edges']), 3)
        self.assertFalse(result['capabilities']['profiling'])
        self.assertEqual(inspect('__demo__', 'node-0', 0)['weights']['count'], 784)

    def test_capability_disables_profiling_without_runtime(self):
        from unittest.mock import patch
        with patch('mlmonitor.common.hardware', return_value={'providers': []}):
            result = demo()
        self.assertFalse(result['capabilities']['profiling'])

    def test_unknown_dimensions(self):
        self.assertIsNone(product([1, 'batch', 32]))
        self.assertEqual(product([]), 1)

    def test_safetensors_metadata_and_row_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.safetensors'
            write_safetensors(path, {'dense.weight': ([2, 3], [1, -2, 0, 4, 5, 6]), 'dense.bias': ([2], [0, 1])})
            result = analyze(path)
            self.assertEqual(result['summary']['parameters'], 8)
            self.assertEqual(result['summary']['weightBytes'], 32)
            self.assertEqual(result['edges'], [])
            unit = inspect(path, 'tensor-0', 0)
            self.assertEqual(unit['weights']['count'], 3)
            self.assertEqual(unit['weights']['nonzero'], 2)
            self.assertEqual(unit['weights']['min'], -2)
            self.assertAlmostEqual(unit['weights']['mean'], -1 / 3)
            with self.assertRaises(AnalysisError):
                inspect(path, 'tensor-0', 2)

    def test_safetensors_rejects_truncation_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.safetensors'
            for payload in [b'', struct.pack('<Q', 99999) + b'{}']:
                path.write_bytes(payload)
                with self.assertRaises(AnalysisError):
                    safetensors_header(path)
            header = {'a': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}, 'b': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}
            raw = json.dumps(header).encode()
            path.write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(4))
            with self.assertRaises(AnalysisError):
                safetensors_header(path)

    def test_cli_stdout_protocol_and_errors(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(['demo'])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())['schemaVersion'], '1.0')
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = main(['analyze', '/missing/model.onnx'])
        self.assertEqual(code, 1)
        self.assertIn('does not exist', err.getvalue())

    def test_pytorch_preflight_rejects_executable_archive_and_legacy(self):
        from mlmonitor.pytorch import load_state_dict
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'script.pt'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('script/constants.pkl', b'not loaded')
            with self.assertRaisesRegex(AnalysisError, 'TorchScript'):
                load_state_dict(path)
            path.write_bytes(b'legacy pickle data')
            with self.assertRaisesRegex(AnalysisError, 'Legacy non-ZIP'):
                load_state_dict(path)


@unittest.skipUnless(importlib.util.find_spec('onnx'), 'optional onnx dependency not installed')
class OnnxTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper, TensorProto
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'dense.onnx'
        graph = helper.make_graph([
            helper.make_node('Gemm', ['x', 'w', 'b'], ['hidden'], name='dense'),
            helper.make_node('Relu', ['hidden'], ['y'], name='activation'),
        ], 'dense', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2])], [numpy_helper.from_array(np.array([[1, 2], [3, 4], [5, 6]], np.float32), 'w'), numpy_helper.from_array(np.array([.1, .2], np.float32), 'b')])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
        model.ir_version = 9
        onnx.save(model, self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_structure_cost_and_output_unit_orientation(self):
        result = analyze(self.path)
        self.assertEqual(result['summary']['parameters'], 8)
        self.assertEqual(result['summary']['estimatedMacs'], 6)
        self.assertEqual(result['nodes'][0]['outputShapes'], [[1, 2]])
        self.assertEqual(result['edges'][0]['tensor'], 'hidden')
        unit = inspect(self.path, 'node-0', 1)
        self.assertEqual(unit['weights']['sample'], [2, 4, 6])
        self.assertAlmostEqual(unit['bias'], .2, places=6)

    @unittest.skipUnless(importlib.util.find_spec('onnxruntime'), 'optional runtime not installed')
    def test_real_profile_and_static_shape_validation(self):
        from mlmonitor.profiling import profile
        result = profile(self.path, iterations=2)
        self.assertEqual(result['inputShapes'], {'x': [1, 3]})
        self.assertGreater(result['latencyMs']['mean'], 0)
        self.assertTrue(result['nodes'])
        self.assertTrue(any(n['provider'] == 'CPUExecutionProvider' for n in result['nodes']))
        with self.assertRaisesRegex(AnalysisError, 'conflicts'):
            profile(self.path, iterations=1, shapes={'x': [1, 4]})

    def test_shared_weights_count_once(self):
        import onnx
        model = onnx.load(self.path)
        model.graph.node.append(onnx.helper.make_node('Gemm', ['x', 'w', 'b'], ['unused'], name='shared_dense'))
        onnx.save(model, self.path)
        result = analyze(self.path)
        self.assertEqual(result['summary']['parameters'], 8)
        self.assertEqual(result['nodes'][2]['parameters'], 8)

    def test_external_data_path_traversal_rejected(self):
        import onnx
        model = onnx.load(self.path)
        tensor = model.graph.initializer[0]
        tensor.ClearField('raw_data')
        tensor.data_location = onnx.TensorProto.EXTERNAL
        record = tensor.external_data.add()
        record.key, record.value = 'location', '../outside.bin'
        onnx.save(model, self.path)
        with self.assertRaisesRegex(AnalysisError, 'within the model directory'):
            analyze(self.path)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch not installed')
class PyTorchTests(unittest.TestCase):
    def test_plain_state_dict_and_neuron_row(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.pt'
            torch.save({'state_dict': {'dense.weight': torch.tensor([[1., 2., 3.], [4., 5., 6.]]), 'dense.bias': torch.zeros(2)}}, path)
            result = analyze(path)
            self.assertEqual(result['model']['format'], 'PyTorch state_dict')
            self.assertEqual(result['summary']['parameters'], 8)
            self.assertEqual(inspect(path, 'tensor-0', 1)['weights']['sample'], [4, 5, 6])

    def test_custom_objects_are_not_loaded(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'module.pt'
            torch.save(torch.nn.Linear(3, 2), path)
            with self.assertRaisesRegex(AnalysisError, 'weights_only=True'):
                analyze(path)


@unittest.skipUnless(importlib.util.find_spec('coremltools'), 'optional Core ML tools not installed')
class CoreMLTests(unittest.TestCase):
    def test_static_neural_network_without_compilation(self):
        import coremltools as ct
        import numpy as np
        builder = ct.models.neural_network.NeuralNetworkBuilder([('x', ct.models.datatypes.Array(3))], [('y', ct.models.datatypes.Array(2))])
        builder.add_inner_product('dense', np.ones((2, 3), dtype=np.float32), np.zeros(2, dtype=np.float32), 3, 2, True, 'x', 'y')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'dense.mlmodel'
            ct.utils.save_spec(builder.spec, str(path))
            result = analyze(path)
        self.assertEqual(result['summary']['parameters'], 8)
        self.assertEqual(result['nodes'][0]['opType'], 'Gemm')
        import platform
        self.assertEqual(result['capabilities']['profiling'], platform.system() == 'Darwin')  # multi-array inputs are benchmarkable on macOS only


if __name__ == '__main__':
    unittest.main()
