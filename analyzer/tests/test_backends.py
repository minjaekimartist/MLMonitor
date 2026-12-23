import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mlmonitor.backends import (backend_status, discover_devices, parse_amd_smi,
                               parse_nvidia_smi, parse_rocm_smi, provider_setup)
from mlmonitor.common import AnalysisError
from mlmonitor.profiling import profile


class DiscoveryTests(unittest.TestCase):
    def test_nvidia_inventory_keeps_memory_driver_and_handles_quoted_names(self):
        devices = parse_nvidia_smi('0, "NVIDIA Device, test", 24576, 580.1, GPU-123\n1, Second GPU, N/A, 580.1, GPU-456\nmalformed\n')
        self.assertEqual(len(devices), 2)
        self.assertEqual(devices[0]['name'], 'NVIDIA Device, test')
        self.assertEqual(devices[0]['memoryBytes'], 24576 * 1024 ** 2)
        self.assertEqual(devices[0]['driver'], '580.1')
        self.assertIsNone(devices[1]['memoryBytes'])

    def test_rocm_inventory_uses_byte_units_and_card_indices(self):
        data = {'system': {'Driver version': '6.12'}, 'card2': {'Card series': 'AMD Instinct MI300X', 'VRAM Total Memory (B)': '206158430208'}, 'other': {}}
        devices = parse_rocm_smi(json.dumps(data))
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]['id'], '2')
        self.assertEqual(devices[0]['memoryBytes'], 206158430208)
        self.assertEqual(devices[0]['driver'], '6.12')
        self.assertEqual(parse_rocm_smi('not json'), [])

    def test_modern_amd_smi_inventory_and_fallback(self):
        payload = [{'gpu': 0, 'asic': {'market_name': 'AMD Instinct MI350X'}, 'vram': {'size': {'value': 262144, 'unit': 'MB'}}, 'driver': {'version': '6.14'}}]
        self.assertEqual(parse_amd_smi(json.dumps(payload))[0]['memoryBytes'], 262144 * 1024 ** 2)
        self.assertEqual(parse_amd_smi('{"gpu_data": {"unexpected": "record"}}'), [])
        self.assertEqual(parse_amd_smi('{"gpu_data": null}'), [])
        with patch('mlmonitor.backends._run', side_effect=[None, None, json.dumps(payload)]) as run:
            devices = discover_devices()
        self.assertEqual(devices[0]['source'], 'amd-smi')
        self.assertEqual(run.call_args_list[-1].args[0], ['amd-smi', 'static', '--asic', '--vram', '--driver', '--json'])

    def test_installed_providers_are_distinct_from_hardware_inventory(self):
        status = backend_status(['CPUExecutionProvider', 'MIGraphXExecutionProvider'])
        self.assertTrue(next(item for item in status if item['id'] == 'rocm')['available'])
        self.assertFalse(next(item for item in status if item['id'] == 'cuda')['available'])
        self.assertIn('1.23', next(item for item in status if item['id'] == 'rocm-legacy')['detail'])
        with patch('mlmonitor.backends._run', return_value=None):
            self.assertEqual(discover_devices(), [])

    def test_device_configuration_and_validation(self):
        for provider in ['CUDAExecutionProvider', 'ROCMExecutionProvider', 'MIGraphXExecutionProvider']:
            providers, options = provider_setup(provider, 2, False)
            self.assertEqual(providers, [(provider, {'device_id': '2'})])
            self.assertEqual(options, {'device_id': '2'})
        self.assertEqual(provider_setup('CUDAExecutionProvider', 0, True)[0][-1], 'CPUExecutionProvider')
        self.assertEqual(provider_setup('CPUExecutionProvider', 0, False)[0], ['CPUExecutionProvider'])
        for value in [-1, True, '0', 65536]:
            with self.assertRaises(AnalysisError):
                provider_setup('CUDAExecutionProvider', value)
        with self.assertRaises(AnalysisError):
            provider_setup('CPUExecutionProvider', 1)


class FakeNumpy:
    float32 = float64 = float16 = int64 = int32 = int16 = int8 = uint64 = uint32 = uint16 = uint8 = bool_ = 'dtype'

    @staticmethod
    def dtype(value):
        return SimpleNamespace(itemsize=4)

    @staticmethod
    def zeros(shape, dtype):
        return {'shape': shape, 'dtype': dtype}


class ProfileBackendTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / 'test.onnx'
        self.path.touch()
        self.trace_providers = ['CUDAExecutionProvider']
        self.provider = 'CUDAExecutionProvider'
        self.init_providers = None
        self.calls = []
        self.config_entries = {}
        self.fallback_disabled = False

        def options():
            return SimpleNamespace(add_session_config_entry=lambda key, value: self.config_entries.update({key: value}))

        def session(path, **kwargs):
            self.calls.append(kwargs)
            trace_path = Path(kwargs['sess_options'].profile_file_prefix + '.json')

            def trace():
                trace_path.write_text(json.dumps([{'cat': 'Node', 'name': f'op-{i}_kernel_time', 'dur': 20, 'args': {'provider': provider, 'op_name': 'Gemm'}} for i, provider in enumerate(self.trace_providers)]))
                return str(trace_path)

            def disable():
                self.fallback_disabled = True

            return SimpleNamespace(get_providers=lambda: self.init_providers or [self.provider, 'CPUExecutionProvider'],
                                   disable_fallback=disable,
                                   get_inputs=lambda: [SimpleNamespace(name='x', type='tensor(float)', shape=[1, 2])],
                                   run=lambda outputs, feeds: [], end_profiling=trace)

        self.ort = SimpleNamespace(get_available_providers=lambda: [self.provider, 'CPUExecutionProvider'], SessionOptions=options, InferenceSession=session)
        self.patchers = [patch('mlmonitor.profiling.load_onnx'), patch('mlmonitor.profiling.dependency', side_effect=lambda name, extra: FakeNumpy if name == 'numpy' else self.ort)]
        for patcher in self.patchers:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patchers):
            patcher.stop()
        self.directory.cleanup()

    def test_gpu_device_forwarding_and_trace_verification(self):
        result = profile(self.path, self.provider, iterations=1, device_id=2)
        self.assertEqual(self.calls[0]['providers'], [(self.provider, {'device_id': '2'}), 'CPUExecutionProvider'])
        self.assertFalse(self.calls[0]['enable_fallback'])
        self.assertTrue(self.fallback_disabled)
        self.assertEqual(result['deviceId'], 2)
        self.assertTrue(result['placement']['verified'])
        self.assertFalse(result['placement']['cpuFallback'])

    def test_strict_fallback_removes_cpu_and_sets_session_policy(self):
        self.provider = 'MIGraphXExecutionProvider'
        self.trace_providers = [self.provider]
        result = profile(self.path, self.provider, iterations=1, allow_cpu_fallback=False)
        self.assertEqual(self.config_entries, {'session.disable_cpu_ep_fallback': '1'})
        self.assertEqual(self.calls[0]['providers'], [(self.provider, {'device_id': '0'})])
        self.assertFalse(result['allowCpuFallback'])

    def test_cpu_only_trace_is_marked_fallback_not_gpu_verified(self):
        self.trace_providers = ['CPUExecutionProvider']
        result = profile(self.path, self.provider, iterations=1)
        self.assertTrue(result['placement']['cpuFallback'])
        self.assertFalse(result['placement']['verified'])
        with self.assertRaisesRegex(AnalysisError, 'strict no-fallback'):
            profile(self.path, self.provider, iterations=1, allow_cpu_fallback=False)

    def test_missing_trace_never_claims_gpu_verification(self):
        self.trace_providers = []
        result = profile(self.path, self.provider, iterations=1)
        self.assertEqual(result['placement']['observedProviders'], [])
        self.assertFalse(result['placement']['verified'])
        self.assertTrue(any('does not confirm' in note for note in result['notes']))

    def test_provider_init_fallback_is_rejected(self):
        self.init_providers = ['CPUExecutionProvider']
        with self.assertRaisesRegex(AnalysisError, 'failed to initialize'):
            profile(self.path, self.provider, iterations=1)

    def test_unavailable_rocm_explains_current_migraphx_path(self):
        self.ort.get_available_providers = lambda: ['CPUExecutionProvider']
        with self.assertRaisesRegex(AnalysisError, 'MIGraphX'):
            profile(self.path, 'ROCMExecutionProvider', iterations=1)

    def test_missing_runtime_gives_gpu_setup_instead_of_cpu_extra(self):
        def missing(name, extra):
            if name == 'numpy':
                return FakeNumpy
            raise AnalysisError('Missing optional dependency onnxruntime')
        with patch('mlmonitor.profiling.dependency', side_effect=missing):
            with self.assertRaisesRegex(AnalysisError, 'CUDA-enabled'):
                profile(self.path, 'CUDAExecutionProvider', iterations=1)
            with self.assertRaisesRegex(AnalysisError, 'MIGraphX'):
                profile(self.path, 'MIGraphXExecutionProvider', iterations=1)


if __name__ == '__main__':
    unittest.main()
