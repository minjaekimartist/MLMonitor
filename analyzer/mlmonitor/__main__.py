from __future__ import annotations

import argparse
import contextlib
import json
import sys


def parser():
    result = argparse.ArgumentParser(description='ML Monitor local model analyzer')
    commands = result.add_subparsers(dest='command', required=True)
    analyze = commands.add_parser('analyze', help='Inspect model structure and weight metadata')
    analyze.add_argument('path')
    commands.add_parser('demo', help='Show a deterministic illustrative classifier')
    commands.add_parser('hardware', help='Discover host hardware and runtime providers')
    profile = commands.add_parser('profile', help='Benchmark ONNX with explicit synthetic inputs')
    profile.add_argument('path')
    profile.add_argument('--provider', default='CPUExecutionProvider')
    profile.add_argument('--iterations', type=int, default=20)
    profile.add_argument('--shapes', default='{}', help='JSON map from input name to concrete dimensions')
    profile.add_argument('--device-id', type=int, default=0, help='Runtime-visible CUDA/ROCm/MIGraphX GPU index (default: 0)')
    profile.add_argument('--no-cpu-fallback', action='store_true', help='Reject accelerator sessions requiring CPU operators')
    doctor = commands.add_parser('doctor', help='Validate a provider and its telemetry end to end on this machine')
    doctor.add_argument('--provider', default='CPUExecutionProvider')
    doctor.add_argument('--device-id', type=int, default=0)
    doctor.add_argument('--iterations', type=int, default=50)
    runs = commands.add_parser('runs', help='Read locally tracked experiment runs')
    actions = runs.add_subparsers(dest='action', required=True)
    listing = actions.add_parser('list', help='List runs, newest first')
    show = actions.add_parser('show', help='Show config, summary and metric series')
    show.add_argument('ids', nargs='+')
    show.add_argument('--points', type=int, default=600, help='Maximum points per metric')
    for item in (listing, show):
        item.add_argument('--dir', help='Tracking directory (default: $MLMONITOR_DIR or ~/.mlmonitor)')
    neuron = commands.add_parser('neuron', help='Inspect an output unit/channel or stored tensor row')
    neuron.add_argument('path')
    neuron.add_argument('--node', required=True)
    neuron.add_argument('--index', type=int, default=0)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        # Framework import diagnostics cannot corrupt the machine-readable stdout protocol.
        with contextlib.redirect_stdout(sys.stderr):
            if args.command == 'analyze':
                from .formats import analyze
                result = analyze(args.path)
            elif args.command == 'demo':
                from .demo import demo
                result = demo()
            elif args.command == 'hardware':
                from .common import hardware
                result = hardware()
            elif args.command == 'profile':
                from .profiling import profile
                result = profile(args.path, args.provider, args.iterations, json.loads(args.shapes), args.device_id, not args.no_cpu_fallback)
            elif args.command == 'doctor':
                from .doctor import doctor
                result = doctor(args.provider, args.device_id, args.iterations)
            elif args.command == 'runs':
                from .tracking import list_runs, show_runs
                result = list_runs(args.dir) if args.action == 'list' else show_runs(args.ids, args.dir, args.points)
            else:
                from .neurons import inspect
                result = inspect('__demo__' if args.path == 'demo' else args.path, args.node, args.index)
        print(json.dumps(result, allow_nan=False, separators=(',', ':')))
        return 0 if args.command != 'doctor' or result['passed'] else 2
    except Exception as exc:
        print(json.dumps({'error': str(exc), 'kind': type(exc).__name__}, allow_nan=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
