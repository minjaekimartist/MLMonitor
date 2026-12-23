"""Regression budgets for large inputs. Budgets are deliberately loose (about 5-10x the measured values on a laptop)
so only real regressions, such as loading whole tensors or quadratic graph work, trip them. Each measurement runs in
a fresh interpreter so peak memory is not polluted by other tests."""
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
has = lambda name: importlib.util.find_spec(name) is not None

CHILD = """
import json, resource, sys, time
sys.path.insert(0, {root!r})
from mlmonitor.formats import analyze
from mlmonitor.neurons import inspect
start = time.perf_counter()
kind, path = sys.argv[1], sys.argv[2]
result = analyze(path) if kind == 'analyze' else inspect(path, 'node-0', 5)
seconds = time.perf_counter() - start
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({{'seconds': seconds, 'peakBytes': peak if sys.platform == 'darwin' else peak * 1024, 'jsonBytes': len(json.dumps(result))}}))
"""


def measure(kind, path):
    out = subprocess.run([sys.executable, '-c', CHILD.format(root=str(ROOT)), kind, str(path)], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


class SafetensorsScale(unittest.TestCase):
    def test_thousands_of_tensors_in_a_multi_gib_file(self):
        header, offset = {}, 0
        for i in range(5000):
            size = 4 * 1000 * (1 + i % 3)
            header[f'layers.{i}.weight'] = {'dtype': 'F32', 'shape': [size // 4000, 1000], 'data_offsets': [offset, offset + size]}
            offset += size
        big = 2 * 1024 ** 3
        header['embed'] = {'dtype': 'F32', 'shape': [big // 4 // 4096, 4096], 'data_offsets': [offset, offset + big]}
        offset += big
        raw = json.dumps(header).encode()
        raw += b' ' * ((8 - len(raw) % 8) % 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'huge.safetensors'
            with path.open('wb') as f:  # sparse: only the header is physically written
                f.write(struct.pack('<Q', len(raw)))
                f.write(raw)
                f.truncate(8 + len(raw) + offset)
            result = measure('analyze', path)
        self.assertLess(result['seconds'], 10)
        self.assertLess(result['peakBytes'], 300 * 1024 ** 2, 'header-only reads must not map or load tensor data')
        self.assertLess(result['jsonBytes'], 30 * 1024 ** 2)


@unittest.skipUnless(has('onnx') and has('numpy'), 'ONNX extras are required')
class OnnxScale(unittest.TestCase):
    def test_three_thousand_node_chain(self):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        n, d = 3000, 16
        inits = [numpy_helper.from_array(np.zeros((d, d), np.float32), f'w{i}') for i in range(n)]
        nodes = [helper.make_node('MatMul', ['x' if i == 0 else f'h{i - 1}', f'w{i}'], ['y' if i == n - 1 else f'h{i}'], name=f'mm{i}') for i in range(n)]
        graph = helper.make_graph(nodes, 'g', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, d])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, d])], inits)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'chain.onnx'
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9), str(path))
            result = measure('analyze', path)
        self.assertLess(result['seconds'], 15)
        self.assertLess(result['peakBytes'], 1024 ** 3)
        self.assertLess(result['jsonBytes'], 20 * 1024 ** 2)

    def test_unit_inspection_of_external_data_does_not_load_the_tensor(self):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        rows = 8192  # 8192 x 8192 float32 = 256 MiB
        weights = numpy_helper.from_array(np.zeros((rows, rows), np.float32), 'w')
        graph = helper.make_graph([helper.make_node('MatMul', ['x', 'w'], ['y'], name='mm')], 'g', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, rows])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, rows])], [weights])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.onnx'
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9), str(path), save_as_external_data=True, all_tensors_to_one_file=True, location='m.bin', size_threshold=0)
            del weights, graph
            result = measure('neuron', path)
        self.assertLess(result['seconds'], 15)
        self.assertLess(result['peakBytes'], 230 * 1024 ** 2, 'one column must be read through a memory map, not the full 256 MiB tensor')


if __name__ == '__main__':
    unittest.main()
