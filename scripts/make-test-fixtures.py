"""Writes large/real fixtures for UI and scale tests: python scripts/make-test-fixtures.py OUTDIR [NODES]."""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
d = 16
inits = [numpy_helper.from_array(np.zeros((d, d), np.float32), f'w{i}') for i in range(n)]
nodes = [helper.make_node('MatMul', ['x' if i == 0 else f'h{i - 1}', f'w{i}'], ['y' if i == n - 1 else f'h{i}'], name=f'mm{i}') for i in range(n)]
graph = helper.make_graph(nodes, 'chain', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, d])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, d])], inits)
onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9), str(out / f'chain{n}.onnx'))
print(out / f'chain{n}.onnx')

# Optional native-format fixtures; skipped silently when their dependencies are missing.
import importlib.util, platform
if platform.system() == 'Darwin' and importlib.util.find_spec('coremltools'):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 16))])
    def program(x):
        return mb.linear(x=x, weight=np.ones((4, 16), np.float32))
    ct.convert(program, convert_to='mlprogram').save(str(out / 'net.mlpackage'))
    print(out / 'net.mlpackage')
if importlib.util.find_spec('tflite') and importlib.util.find_spec('numpy'):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'analyzer' / 'tests'))
    from test_additional_formats import tflite_fixture
    tflite_fixture(out / 'dense.tflite')
    print(out / 'dense.tflite')
