"""Resource sampling around a benchmark's measured runs.

Everything here is observational and best-effort: a missing vendor tool, an unexpected
output format, or a slow call yields fewer samples, never a failed benchmark. GPU numbers
come from the vendor utility for the whole device, so other processes' load is included.
"""
from __future__ import annotations

import csv
import io
import json
try:
    import resource  # POSIX only
except ImportError:  # Windows
    resource = None
import sys
import threading
import time

from .backends import _positive_bytes, _run

INTERVAL_S = 0.25
MIN_WINDOW_S = 0.05  # CPU time has coarse granularity; shorter windows are noise.
MAX_SAMPLES = 2000
NVIDIA_PROVIDERS = {'CUDAExecutionProvider', 'TensorrtExecutionProvider'}
AMD_PROVIDERS = {'ROCMExecutionProvider', 'MIGraphXExecutionProvider'}


def parse_nvidia_usage(text):
    """`nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits` for one GPU."""
    for row in csv.reader(io.StringIO(text), skipinitialspace=True):
        if len(row) == 2:
            util, used = row[0].strip(), _positive_bytes(row[1], 1024 * 1024)
            try:
                percent = float(util)
            except ValueError:
                continue
            if 0 <= percent <= 100:
                return {'utilization': percent, 'memoryBytes': used}
    return None


def parse_rocm_usage(text, device_id):
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    card = data.get(f'card{device_id}') if isinstance(data, dict) else None
    if not isinstance(card, dict):
        return None
    try:
        percent = float(str(card.get('GPU use (%)')).strip().rstrip('%'))
    except ValueError:
        return None
    if not 0 <= percent <= 100:
        return None
    return {'utilization': percent, 'memoryBytes': _positive_bytes(card.get('VRAM Total Used Memory (B)'))}


def parse_amd_usage(text):
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    records = data if isinstance(data, list) else data.get('gpu_data', [data]) if isinstance(data, dict) else []
    record = records[0] if records and isinstance(records[0], dict) else None
    if record is None:
        return None
    usage = record.get('usage', {}).get('gfx_activity') if isinstance(record.get('usage'), dict) else None
    value = usage.get('value') if isinstance(usage, dict) else usage
    try:
        percent = float(value)
    except (TypeError, ValueError):
        return None
    if not 0 <= percent <= 100:
        return None
    used = record.get('mem_usage', {}).get('used_vram') if isinstance(record.get('mem_usage'), dict) else None
    memory = None
    if isinstance(used, dict):
        multiplier = {'B': 1, 'MB': 1024 * 1024, 'MIB': 1024 * 1024, 'GB': 1024 ** 3, 'GIB': 1024 ** 3}.get(str(used.get('unit', '')).upper())
        memory = _positive_bytes(used.get('value'), multiplier) if multiplier else None
    return {'utilization': percent, 'memoryBytes': memory}


def gpu_reader(provider, device_id):
    """Returns (source, callable) or None when this provider has no supported utility."""
    if not isinstance(device_id, int) or not 0 <= device_id <= 1023:
        return None
    if provider in NVIDIA_PROVIDERS:
        return 'nvidia-smi', lambda: (lambda out: parse_nvidia_usage(out) if out else None)(_run(['nvidia-smi', '-i', str(device_id), '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits']))
    if provider in AMD_PROVIDERS:
        def read():
            out = _run(['amd-smi', 'metric', '-g', str(device_id), '--usage', '--mem-usage', '--json'])
            result = parse_amd_usage(out) if out else None
            if result is None:
                out = _run(['rocm-smi', '-d', str(device_id), '--showuse', '--showmemuse', '--showmeminfo', 'vram', '--json'])
                result = parse_rocm_usage(out, device_id) if out else None
            return result
        return 'amd-smi/rocm-smi', read
    return None


def peak_rss():
    """Peak resident memory of this process.

    Linux inherits ru_maxrss from the parent across fork+exec, so an analyzer launched by a large parent (the editor's
    extension host, a test runner) would report the parent's peak. VmHWM belongs to this process's own address space.
    """
    try:
        with open('/proc/self/status') as status:
            for line in status:
                if line.startswith('VmHWM:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    if resource is not None:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == 'darwin' else peak * 1024)  # macOS reports bytes, other Unix KiB
    return _windows_peak_working_set()


def _windows_peak_working_set():
    """PeakWorkingSetSize from GetProcessMemoryInfo; 0 when unavailable."""
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                        ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                        ('PeakPagefileUsage', ctypes.c_size_t)]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    except (OSError, AttributeError, ImportError):
        pass
    return 0


def _summary(values):
    return {'mean': sum(values) / len(values), 'max': max(values)} if values else None


class Telemetry:
    def __init__(self, provider=None, device_id=0):
        self._reader = gpu_reader(provider, device_id) if provider else None
        self._cpu, self._gpu, self._mem = [], [], []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._wall = self._process = self._elapsed = None
        self.result = None

    def _loop(self):
        wall, process = time.perf_counter(), time.process_time()
        while not self._stop.wait(INTERVAL_S):
            now_wall, now_process = time.perf_counter(), time.process_time()
            if now_wall > wall and len(self._cpu) < MAX_SAMPLES:
                self._cpu.append(100 * (now_process - process) / (now_wall - wall))
            wall, process = now_wall, now_process
            if self._reader and len(self._gpu) < MAX_SAMPLES:
                try:
                    sample = self._reader[1]()
                except Exception:
                    sample = None
                if sample:
                    self._gpu.append(sample['utilization'])
                    if sample['memoryBytes'] is not None:
                        self._mem.append(sample['memoryBytes'])

    def __enter__(self):
        self._wall, self._process = time.perf_counter(), time.process_time()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)
        elapsed = time.perf_counter() - self._wall
        if not self._cpu and elapsed >= MIN_WINDOW_S:  # Short runs: report the whole window as a single sample.
            self._cpu.append(100 * (time.process_time() - self._process) / elapsed)
        notes = [f'Sampled about every {int(INTERVAL_S * 1000)} ms during the measured runs only; runs shorter than that report one whole-run CPU average (or none under 50 ms) and no GPU samples. CPU percent is this analyzer process (100 = one core).',
                 'Peak resident memory is the process high-water mark since it started, including model loading.']
        gpu = None
        if self._reader:
            if self._gpu:
                gpu = {'source': self._reader[0], 'samples': len(self._gpu), 'utilizationPercent': _summary(self._gpu), 'memoryUsedBytes': {'max': max(self._mem)} if self._mem else None}
                notes.append('GPU values come from the vendor utility for the whole device and include other processes. Utilization is the fraction of time a kernel was running, not how fully the chip was used.')
            else:
                notes.append(f'No GPU samples were collected from {self._reader[0]}; the utility may be missing, unsupported, or too slow for this run length.')
        self.result = {'intervalMs': int(INTERVAL_S * 1000), 'durationMs': elapsed * 1000, 'samples': len(self._cpu), 'cpuProcessPercent': _summary(self._cpu), 'peakRssBytes': peak_rss(), 'gpu': gpu, 'notes': notes}
        return False
