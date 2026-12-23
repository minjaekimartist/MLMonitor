import importlib.util
import tempfile
import unittest
from pathlib import Path

has = lambda name: importlib.util.find_spec(name) is not None


@unittest.skipUnless(has('onnx') and has('numpy'), 'ONNX extras are required')
class ExternalDataUnitTests(unittest.TestCase):
    def build(self, tmp, rows=64, cols=48):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        weights = np.random.default_rng(1).standard_normal((rows, cols)).astype(np.float32)
        graph = helper.make_graph([helper.make_node('MatMul', ['x', 'w'], ['y'], name='mm')], 'g',
                                  [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, rows])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, cols])],
                                  [numpy_helper.from_array(weights, 'w')])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
        path = Path(tmp) / 'm.onnx'
        onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location='m.bin', size_threshold=0)
        return path, weights

    def test_unit_values_come_from_the_memory_mapped_column(self):
        from mlmonitor.neurons import inspect
        with tempfile.TemporaryDirectory() as tmp:
            path, weights = self.build(tmp)
            result = inspect(str(path), 'node-0', 7)
        self.assertEqual(result['weights']['count'], 64)
        self.assertAlmostEqual(result['weights']['mean'], float(weights[:, 7].mean()), places=5)
        self.assertAlmostEqual(result['weights']['sample'][0], float(weights[0, 7]), places=6)

    def test_in_file_raw_weights_are_viewed_not_copied(self):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from mlmonitor.neurons import _raw_view, inspect
        weights = np.arange(12, dtype=np.float32).reshape(4, 3)
        graph = helper.make_graph([helper.make_node('MatMul', ['x', 'w'], ['y'], name='mm')], 'g',
                                  [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 4])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3])],
                                  [numpy_helper.from_array(weights, 'w')])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'inline.onnx'
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9), str(path))
            tensor = onnx.load(str(path)).graph.initializer[0]
            view = _raw_view(onnx, tensor)
            self.assertFalse(view.flags.owndata, 'a view over raw_data, not a copy')
            result = inspect(str(path), 'node-0', 1)
        self.assertEqual(result['weights']['sample'][:4], [1.0, 4.0, 7.0, 10.0])

    def test_out_of_range_index_and_truncated_data_are_rejected(self):
        from mlmonitor.common import AnalysisError
        from mlmonitor.neurons import inspect
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.build(tmp)
            with self.assertRaisesRegex(AnalysisError, 'between 0 and 47'):
                inspect(str(path), 'node-0', 48)
            data = Path(tmp) / 'm.bin'
            data.write_bytes(data.read_bytes()[:100])
            with self.assertRaisesRegex(AnalysisError, 'shorter than the tensor'):
                inspect(str(path), 'node-0', 0)


if __name__ == '__main__':
    unittest.main()
