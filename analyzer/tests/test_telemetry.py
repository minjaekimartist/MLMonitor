import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from mlmonitor import telemetry
from mlmonitor.telemetry import Telemetry, gpu_reader, parse_amd_usage, parse_nvidia_usage, parse_rocm_usage


class ParserTests(unittest.TestCase):
    def test_nvidia_usage(self):
        self.assertEqual(parse_nvidia_usage('87, 10240\n'), {'utilization': 87.0, 'memoryBytes': 10240 * 1024 * 1024})
        self.assertIsNone(parse_nvidia_usage('[N/A], [N/A]\n'))
        self.assertIsNone(parse_nvidia_usage('250, 10\n'), 'out-of-range utilization is rejected')
        self.assertIsNone(parse_nvidia_usage('garbage'))

    def test_rocm_usage(self):
        text = '{"card1": {"GPU use (%)": "42", "VRAM Total Used Memory (B)": "2147483648"}}'
        self.assertEqual(parse_rocm_usage(text, 1), {'utilization': 42.0, 'memoryBytes': 2147483648})
        self.assertIsNone(parse_rocm_usage(text, 0))
        self.assertIsNone(parse_rocm_usage('not json', 0))

    def test_amd_smi_usage_units(self):
        text = '{"gpu_data": [{"gpu": 0, "usage": {"gfx_activity": {"value": 12, "unit": "%"}}, "mem_usage": {"used_vram": {"value": 512, "unit": "MB"}}}]}'
        self.assertEqual(parse_amd_usage(text), {'utilization': 12.0, 'memoryBytes': 512 * 1024 * 1024})
        self.assertIsNone(parse_amd_usage('{"gpu_data": []}'))

    def test_reader_selection_and_device_bounds(self):
        self.assertEqual(gpu_reader('CUDAExecutionProvider', 0)[0], 'nvidia-smi')
        self.assertEqual(gpu_reader('MIGraphXExecutionProvider', 0)[0], 'amd-smi/rocm-smi')
        self.assertIsNone(gpu_reader('CPUExecutionProvider', 0))
        self.assertIsNone(gpu_reader('CUDAExecutionProvider', -1))
        self.assertIsNone(gpu_reader('CUDAExecutionProvider', 99999))


class PeakMemoryTests(unittest.TestCase):
    def test_child_peak_is_its_own_not_the_parents(self):
        import subprocess
        import sys
        from pathlib import Path
        blob = bytearray(300 * 1024 * 1024)  # raise this process's peak well above a bare interpreter's
        for i in range(0, len(blob), 4096):
            blob[i] = 1
        code = f'import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); from mlmonitor.telemetry import peak_rss; print(peak_rss())'
        child = int(subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout)
        self.assertLess(child, 200 * 1024 * 1024, 'inherited parent peak (Linux ru_maxrss) leaked into the child')
        self.assertGreater(child, 1024 * 1024)


class SamplerTests(unittest.TestCase):
    def test_sub_50ms_run_has_no_cpu_reading(self):
        with Telemetry() as t:
            pass
        self.assertIsNone(t.result['cpuProcessPercent'])
        self.assertEqual(t.result['samples'], 0)

    def test_short_run_reports_whole_window_cpu_and_peak_memory(self):
        with Telemetry() as t:
            end = time.perf_counter() + 0.1
            while time.perf_counter() < end:
                pass
        result = t.result
        self.assertEqual(result['samples'], 1)
        self.assertGreater(result['cpuProcessPercent']['mean'], 30)
        self.assertGreater(result['peakRssBytes'], 1024 * 1024)
        self.assertIsNone(result['gpu'])

    def test_gpu_samples_are_aggregated_from_the_vendor_utility(self):
        outputs = iter(['50, 1000\n', '70, 2000\n'] + ['70, 2000\n'] * 50)
        with patch.object(telemetry, 'INTERVAL_S', 0.02), patch.object(telemetry, '_run', side_effect=lambda command: next(outputs)):
            with Telemetry('CUDAExecutionProvider', 0) as t:
                time.sleep(0.25)
        gpu = t.result['gpu']
        self.assertEqual(gpu['source'], 'nvidia-smi')
        self.assertGreaterEqual(gpu['samples'], 2)
        self.assertEqual(gpu['utilizationPercent']['max'], 70.0)
        self.assertEqual(gpu['memoryUsedBytes']['max'], 2000 * 1024 * 1024)

    def test_missing_utility_is_reported_not_fatal(self):
        with patch.object(telemetry, 'INTERVAL_S', 0.02), patch.object(telemetry, '_run', return_value=None):
            with Telemetry('CUDAExecutionProvider', 0) as t:
                time.sleep(0.1)
        self.assertIsNone(t.result['gpu'])
        self.assertTrue(any('No GPU samples' in note for note in t.result['notes']))

    def test_reader_exceptions_do_not_break_sampling(self):
        with patch.object(telemetry, 'INTERVAL_S', 0.02), patch.object(telemetry, '_run', side_effect=RuntimeError('boom')):
            with Telemetry('CUDAExecutionProvider', 0) as t:
                time.sleep(0.1)
        self.assertIsNone(t.result['gpu'])


if __name__ == '__main__':
    unittest.main()


class WindowsPortabilityTests(unittest.TestCase):
    """Windows has no `resource` module and no os.pread; simulate both and check the analyzer still works."""

    def test_imports_without_resource_module(self):
        code = (
            "import sys\n"
            "sys.modules['resource'] = None\n"  # makes `import resource` raise ImportError
            "from mlmonitor import telemetry\n"
            "assert telemetry.resource is None\n"
            "assert telemetry.peak_rss() >= 0\n"
        )
        root = Path(__file__).resolve().parents[1]
        done = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_column_read_without_pread(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy not installed')
        from mlmonitor import neurons
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'm.bin'
            matrix = np.arange(12, dtype='<f4').reshape(4, 3)
            matrix.tofile(path)
            mapped = np.memmap(path, dtype='<f4', mode='r', shape=(4, 3))
            with patch.object(neurons, '_HAS_PREAD', False):
                column = neurons._column(mapped, 1)
            self.assertEqual(column.tolist(), matrix[:, 1].tolist())
            del mapped
