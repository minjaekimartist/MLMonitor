"""`mlmonitor doctor`: validate an accelerator end to end on the machine it runs on.

Builds a small MatMul chain with the `onnx` package, benchmarks it with CPU fallback
disabled, and checks that the runtime trace and vendor telemetry agree. Each check is
reported separately so a failure points at the layer that broke (driver, runtime,
placement, or telemetry).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from .common import AnalysisError, dependency, hardware


def _model(path, size=1024, depth=8):
    np = dependency('numpy', 'profile')
    onnx = dependency('onnx', 'onnx')
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(0)
    weights = [numpy_helper.from_array((rng.standard_normal((size, size)) / size ** .5).astype(np.float32), f'w{i}') for i in range(depth)]
    nodes = [helper.make_node('MatMul', ['x' if i == 0 else f'h{i - 1}', f'w{i}'], [f'h{i}' if i < depth - 1 else 'y'], name=f'matmul{i}') for i in range(depth)]
    graph = helper.make_graph(nodes, 'doctor', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [64, size])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [64, size])], weights)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9), str(path))


def doctor(provider='CPUExecutionProvider', device_id=0, iterations=50):
    from .profiling import profile
    checks = []

    def check(name, ok, detail):
        checks.append({'name': name, 'ok': bool(ok), 'detail': detail})
        return ok

    host = hardware()
    check('runtime lists provider', provider in host['providers'], f'Installed providers: {", ".join(host["providers"]) or "none"}')
    gpu = provider != 'CPUExecutionProvider'
    if gpu:
        check('GPU inventory found', host['devices'], f'{len(host["devices"])} device(s): ' + '; '.join(f'{d["id"]}={d["name"]}' for d in host['devices']))
        check('requested device is in inventory', any(str(d['id']) == str(device_id) for d in host['devices']), f'Inventory indices can differ from runtime-visible IDs when visibility variables remap GPUs (device_id={device_id}).')
    result = None
    if checks[0]['ok']:
        with tempfile.TemporaryDirectory(prefix='mlmonitor-doctor-') as tmp:
            path = Path(tmp) / 'doctor.onnx'
            try:
                _model(path)
                result = profile(path, provider, iterations, {}, device_id, not gpu)
                check('benchmark completes' + (' without CPU fallback' if gpu else ''), True, f'median {result["latencyMs"]["median"]:.2f} ms over {iterations} runs')
            except AnalysisError as exc:
                check('benchmark completes' + (' without CPU fallback' if gpu else ''), False, str(exc))
    if result:
        placement = result.get('placement', {})
        check('trace confirms requested provider ran operators', placement.get('verified'), f'Observed providers: {", ".join(placement.get("observedProviders", [])) or "none"}')
        telemetry = result['telemetry']
        check('process telemetry sampled', telemetry['peakRssBytes'] > 0, f'peak RSS {telemetry["peakRssBytes"] / 2**20:.0f} MiB, {telemetry["samples"]} CPU sample(s)')
        if gpu:
            sampled = telemetry['gpu']
            check('vendor utility returned GPU utilization', sampled, 'No samples: nvidia-smi/amd-smi/rocm-smi is missing, failed, or the run was too short.' if not sampled else f'{sampled["source"]}: mean {sampled["utilizationPercent"]["mean"]:.0f}% over {sampled["samples"]} samples')
    return {'provider': provider, 'deviceId': device_id, 'passed': bool(checks) and all(c['ok'] for c in checks), 'checks': checks, 'profile': result}
