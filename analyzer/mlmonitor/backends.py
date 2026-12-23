"""Bounded hardware inventory and ONNX provider configuration.

Discovery is read-only and intentionally does not import PyTorch/TensorFlow or
initialize an accelerator context. Runtime availability is reported separately.
"""
from __future__ import annotations

import csv
import io
import json
import math
import shutil
import subprocess
import tempfile

from .common import AnalysisError

GPU_PROVIDERS = {'CUDAExecutionProvider', 'ROCMExecutionProvider', 'MIGraphXExecutionProvider', 'TensorrtExecutionProvider'}
MAX_DISCOVERY_BYTES = 1024 * 1024


def _run(command):
    executable = shutil.which(command[0])
    if not executable:
        return None
    try:
        # A temporary file bounds Python memory even if a broken utility floods stdout.
        with tempfile.TemporaryFile() as output:
            result = subprocess.run([executable, *command[1:]], stdout=output, stderr=subprocess.DEVNULL, timeout=3, check=False)
            if result.returncode or output.tell() > MAX_DISCOVERY_BYTES:
                return None
            output.seek(0)
            return output.read(MAX_DISCOVERY_BYTES).decode('utf-8', errors='replace')
    except (OSError, subprocess.SubprocessError):
        return None


def _positive_bytes(value, multiplier=1):
    try:
        number = float(str(value).strip()) * multiplier
        return int(number) if math.isfinite(number) and number >= 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def parse_nvidia_smi(text):
    devices = []
    for row in csv.reader(io.StringIO(text), skipinitialspace=True):
        if len(row) != 5:
            continue
        index, name, memory, driver, uuid = (value.strip() for value in row)
        if not index.isdigit() or not name:
            continue
        devices.append({'id': index, 'name': name, 'vendor': 'NVIDIA', 'backend': 'CUDA', 'memoryBytes': _positive_bytes(memory, 1024 * 1024), 'driver': driver, 'source': 'nvidia-smi', 'uuid': uuid})
    return devices[:256]


def parse_rocm_smi(text):
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, dict):
        return []
    devices = []
    driver = data.get('system', {}).get('Driver version', '') if isinstance(data.get('system'), dict) else ''
    for card, values in data.items():
        if not card.startswith('card') or not card[4:].isdigit() or not isinstance(values, dict):
            continue
        name = values.get('Card series') or values.get('Card Series') or values.get('Card model') or values.get('Card Model') or values.get('Marketing Name') or 'AMD GPU'
        devices.append({'id': card[4:], 'name': str(name), 'vendor': 'AMD', 'backend': 'ROCm', 'memoryBytes': _positive_bytes(values.get('VRAM Total Memory (B)')), 'driver': str(values.get('Driver version', driver)), 'source': 'rocm-smi'})
    return devices[:256]


def parse_amd_smi(text):
    """Read AMD SMI static JSON; tolerate single-device and multi-device roots."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    records = data if isinstance(data, list) else data.get('gpu_data', [data]) if isinstance(data, dict) else []
    if not isinstance(records, list):
        return []
    devices = []
    for record in records[:256]:
        if not isinstance(record, dict) or 'gpu' not in record:
            continue
        asic, vram, driver = record.get('asic', {}), record.get('vram', {}), record.get('driver', {})
        if not isinstance(asic, dict) or not isinstance(vram, dict) or not isinstance(driver, dict):
            continue
        index = str(record['gpu'])
        if not index.isdigit():
            continue
        # AMD SMI labels its binary-megabyte VRAM count as MB. Preserve unknown units.
        memory = vram.get('size')
        if isinstance(memory, dict):
            multiplier = {'B': 1, 'MB': 1024 * 1024, 'MIB': 1024 * 1024, 'GB': 1024 ** 3, 'GIB': 1024 ** 3}.get(str(memory.get('unit', '')).upper())
            memory = _positive_bytes(memory.get('value'), multiplier) if multiplier else None
        elif isinstance(memory, str) and memory.upper().endswith(' MB'):
            memory = _positive_bytes(memory[:-3], 1024 * 1024)
        else:
            memory = None
        devices.append({'id': index, 'name': str(asic.get('market_name') or asic.get('asic_name') or 'AMD GPU'), 'vendor': 'AMD', 'backend': 'ROCm', 'memoryBytes': memory, 'driver': str(driver.get('version', '')), 'source': 'amd-smi'})
    return devices


def discover_devices():
    devices = []
    nvidia = _run(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version,uuid', '--format=csv,noheader,nounits'])
    if nvidia:
        devices.extend(parse_nvidia_smi(nvidia))
    amd = _run(['rocm-smi', '--showproductname', '--showmeminfo', 'vram', '--showdriverversion', '--json'])
    amd_devices = parse_rocm_smi(amd) if amd else []
    if not amd_devices:
        modern = _run(['amd-smi', 'static', '--asic', '--vram', '--driver', '--json'])
        amd_devices = parse_amd_smi(modern) if modern else []
    devices.extend(amd_devices)
    return devices


def backend_status(providers):
    specs = [
        ('cpu', 'CPU · ONNX Runtime', 'CPUExecutionProvider', 'Install the runtime extra for CPU inference.'),
        ('cuda', 'NVIDIA CUDA', 'CUDAExecutionProvider', 'Install a CUDA-enabled ONNX Runtime build and matching NVIDIA CUDA/cuDNN libraries. CPU-only onnxruntime cannot provide CUDA.'),
        ('rocm', 'AMD ROCm · MIGraphX', 'MIGraphXExecutionProvider', 'Install AMD’s ONNX Runtime build with MIGraphX matching your ROCm version. This is the current AMD execution provider.'),
        ('rocm-legacy', 'AMD ROCm · legacy provider', 'ROCMExecutionProvider', 'Legacy ROCMExecutionProvider was removed from ONNX Runtime 1.23. Prefer MIGraphX for current ROCm installations.'),
    ]
    return [{'id': id_, 'label': label, 'provider': provider, 'available': provider in providers,
             'detail': 'Advertised by the installed runtime. Device initialization and actual operator placement are checked during profiling.' if provider in providers else guidance}
            for id_, label, provider, guidance in specs]


def provider_setup(provider, device_id=0, allow_cpu_fallback=True):
    if type(device_id) is not int or not 0 <= device_id <= 65535:
        raise AnalysisError('Device ID must be an integer between 0 and 65535.')
    if type(allow_cpu_fallback) is not bool:
        raise AnalysisError('CPU fallback must be true or false.')
    if provider not in GPU_PROVIDERS and device_id != 0:
        raise AnalysisError('A nonzero device ID is supported only for CUDA, TensorRT, ROCm, and MIGraphX providers.')
    options = {'device_id': str(device_id)} if provider in GPU_PROVIDERS else {}
    providers = [(provider, options)] if options else [provider]
    if provider != 'CPUExecutionProvider' and allow_cpu_fallback:
        providers.append('CPUExecutionProvider')
    return providers, options


def unavailable_provider_message(provider, available):
    guidance = next((backend['detail'] for backend in backend_status([]) if backend['provider'] == provider), 'Install an ONNX Runtime distribution supporting this provider.')
    return f'Execution provider {provider!r} is unavailable. Installed providers: {", ".join(available) or "none"}. {guidance}'
