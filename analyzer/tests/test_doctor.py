import importlib.util
import unittest

has = lambda name: importlib.util.find_spec(name) is not None


@unittest.skipUnless(has('onnx') and has('onnxruntime') and has('numpy'), 'ONNX Runtime extras are required')
class DoctorTests(unittest.TestCase):
    def test_cpu_passes_with_each_layer_reported(self):
        from mlmonitor.doctor import doctor
        result = doctor('CPUExecutionProvider', 0, 5)
        self.assertTrue(result['passed'], result['checks'])
        self.assertEqual([c['name'] for c in result['checks']][:2], ['runtime lists provider', 'benchmark completes'])

    def test_absent_accelerator_fails_without_benchmarking(self):
        from mlmonitor.doctor import doctor
        result = doctor('CUDAExecutionProvider', 0, 5)
        self.assertFalse(result['passed'])
        self.assertIsNone(result['profile'])
        self.assertFalse(result['checks'][0]['ok'])


if __name__ == '__main__':
    unittest.main()
