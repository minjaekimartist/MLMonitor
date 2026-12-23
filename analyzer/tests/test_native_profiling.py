import importlib.util
import platform
import tempfile
import unittest
from pathlib import Path

from mlmonitor.common import AnalysisError
from mlmonitor.formats import analyze
from mlmonitor.profiling import profile
from test_additional_formats import tflite_fixture

has = lambda name: importlib.util.find_spec(name) is not None
TFLITE_RUNTIME = has('numpy') and (has('tensorflow') or has('ai_edge_litert') or has('tflite_runtime'))


class DispatchTests(unittest.TestCase):
    def test_unsupported_suffix_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.safetensors'
            path.write_bytes(b'x')
            with self.assertRaisesRegex(AnalysisError, 'ONNX, TFLite and Core ML'):
                profile(path)


@unittest.skipUnless(has('tflite') and TFLITE_RUNTIME, 'TFLite schema and an interpreter are required')
class TFLiteProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'dense.tflite'
        tflite_fixture(self.path)

    def test_capability_lists_only_the_interpreter(self):
        caps = analyze(self.path)['capabilities']
        self.assertTrue(caps['profiling'])
        self.assertEqual([p['provider'] for p in caps['profileProviders']], ['TFLiteInterpreter'])

    def test_benchmark_reports_latency_without_placement_claims(self):
        result = profile(self.path, 'TFLiteInterpreter', iterations=3)
        self.assertEqual(result['iterations'], 3)
        self.assertGreater(result['latencyMs']['median'], 0)
        self.assertNotIn('placement', result)
        self.assertEqual(result['nodes'], [])
        self.assertTrue(any('no placement claim' in note for note in result['notes']))

    def test_wrong_provider_unknown_name_and_conflicting_shape_are_rejected(self):
        name = analyze(self.path)['inputs'][0]['name']
        with self.assertRaisesRegex(AnalysisError, 'TFLiteInterpreter'):
            profile(self.path, 'CPUExecutionProvider')
        with self.assertRaisesRegex(AnalysisError, 'Unknown input shape names'):
            profile(self.path, 'TFLiteInterpreter', shapes={'nope': [1]})
        with self.assertRaisesRegex(AnalysisError, 'conflicts|concrete'):
            profile(self.path, 'TFLiteInterpreter', shapes={name: [99, 99, 99]})


@unittest.skipUnless(platform.system() == 'Darwin' and has('coremltools') and has('numpy'), 'Core ML prediction needs macOS and coremltools')
class CoreMLProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import coremltools as ct
        from coremltools.converters.mil import Builder as mb
        cls.tmp = tempfile.TemporaryDirectory()

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 16))])
        def program(x):
            return mb.linear(x=x, weight=np.ones((4, 16), np.float32))
        cls.path = Path(cls.tmp.name) / 'net.mlpackage'
        ct.convert(program, convert_to='mlprogram').save(str(cls.path))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_capability_lists_compute_unit_choices(self):
        providers = [p['provider'] for p in analyze(self.path)['capabilities']['profileProviders']]
        self.assertEqual(providers, ['CoreML:CPU_ONLY', 'CoreML:CPU_AND_GPU', 'CoreML:CPU_AND_NE', 'CoreML:ALL'])

    def test_cpu_only_benchmark_states_that_placement_is_a_request(self):
        result = profile(self.path, 'CoreML:CPU_ONLY', iterations=3)
        self.assertEqual(result['inputShapes'], {'x': [1, 16]})
        self.assertGreater(result['latencyMs']['median'], 0)
        self.assertNotIn('placement', result)
        self.assertTrue(any('request, not evidence' in note for note in result['notes']))

    @unittest.skipUnless(has('PIL'), 'Pillow is required for image inputs')
    def test_fixed_size_image_input_is_benchmarked_with_a_black_image(self):
        import numpy as np
        import coremltools as ct
        from coremltools.converters.mil import Builder as mb

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, 8, 8))])
        def program(x):
            return mb.reduce_mean(x=x, axes=[2, 3], keep_dims=False)
        path = Path(self.tmp.name) / 'image.mlpackage'
        ct.convert(program, inputs=[ct.ImageType(name='x', shape=(1, 3, 8, 8))], convert_to='mlprogram').save(str(path))
        caps = analyze(path)['capabilities']
        self.assertTrue(caps['profiling'], caps)
        result = profile(path, 'CoreML:CPU_ONLY', iterations=3)
        self.assertEqual(result['inputShapes'], {'x': [8, 8]})

    def test_unknown_compute_units_rejected(self):
        with self.assertRaisesRegex(AnalysisError, 'Choose one of'):
            profile(self.path, 'CoreML:NOPE')


if __name__ == '__main__':
    unittest.main()
