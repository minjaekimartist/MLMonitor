"""Local experiment tracking: a small wandb-style API that only writes files on this machine.

    import mlmonitor
    with mlmonitor.init(project='mnist', config={'lr': 1e-3}) as run:
        for step in range(100):
            run.log({'loss': loss}, step=step)

Each run is a directory under ``$MLMONITOR_DIR`` (default ``~/.mlmonitor``) holding ``meta.json``
and an append-only ``metrics.jsonl``. Nothing is uploaded and there is no server.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import platform
import re
import secrets
import sys
import threading
import time
from pathlib import Path

from .common import AnalysisError
from .telemetry import gpu_reader, peak_rss

HEARTBEAT_S = 5.0
STALE_AFTER_S = 60.0  # A "running" run silent this long was killed without finishing.
MAX_RUNS_PER_SHOW = 8
MAX_KEYS = 200
_RUN_ID = re.compile(r'\d{8}-\d{6}-[0-9a-f]{6}')
_NON_FINITE = {'NaN', 'Infinity', '-Infinity'}
_active = []
_hooked = False


def runs_root(directory=None):
    return Path(directory or os.environ.get('MLMONITOR_DIR') or Path.home() / '.mlmonitor').expanduser() / 'runs'


def _number(key, value):
    """A JSON-safe number. NaN and infinities are kept as strings so a diverged loss stays visible."""
    if hasattr(value, 'item'):  # NumPy and framework scalars
        value = value.item()
    if not isinstance(value, (int, float)):
        raise TypeError(f'Metric {key!r} must be a number, got {type(value).__name__}. Put text in config.')
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else 'Infinity' if value > 0 else '-Infinity'
    return int(value) if isinstance(value, bool) else value


def _plain(value):
    """Best-effort JSON conversion for user config."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return str(value)


class Run:
    def __init__(self, project='default', name=None, config=None, directory=None, system_metrics=True):
        created = time.time()
        self.id = f'{time.strftime("%Y%m%d-%H%M%S", time.localtime(created))}-{secrets.token_hex(3)}'
        self.path = runs_root(directory) / self.id
        self.path.mkdir(parents=True)
        self.config = _plain(dict(config or {}))
        self.summary = {}
        self._meta = {'id': self.id, 'project': str(project), 'name': str(name or self.id), 'status': 'running',
                      'createdAt': created, 'updatedAt': created, 'finishedAt': None,
                      'system': {'python': platform.python_version(), 'platform': platform.platform(), 'host': platform.node(),
                                 'script': os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else None}}
        self._lock = threading.RLock()
        self._step = 0
        self._pid = os.getpid()
        self._done = threading.Event()
        self._metrics = open(self.path / 'metrics.jsonl', 'a', encoding='utf-8')
        self._write_meta()
        self._system = system_metrics
        self._gpu = gpu_reader('CUDAExecutionProvider', 0) if system_metrics else None
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()

    def _write_meta(self):
        with self._lock:
            self._meta['updatedAt'] = time.time()
            temporary = self.path / 'meta.json.tmp'
            temporary.write_text(json.dumps({**self._meta, 'config': self.config, 'summary': self.summary}, allow_nan=False), encoding='utf-8')
            for attempt in range(5):
                try:
                    os.replace(temporary, self.path / 'meta.json')
                    return
                except PermissionError:  # Windows: a reader has the file open. Never fail training over this.
                    time.sleep(.02 * (attempt + 1))

    def _append(self, record):
        self._metrics.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
        self._metrics.flush()

    def _heartbeat(self):
        wall, process = time.perf_counter(), time.process_time()
        while not self._done.wait(HEARTBEAT_S):
            try:
                sample = None
                if self._system:
                    now_wall, now_process = time.perf_counter(), time.process_time()
                    sample = {'system/process_cpu_percent': 100 * (now_process - process) / max(now_wall - wall, 1e-9), 'system/peak_rss_bytes': peak_rss()}
                    wall, process = now_wall, now_process
                    gpu = self._gpu[1]() if self._gpu else None
                    if gpu:
                        sample['system/gpu0_percent'] = gpu['utilization']
                        if gpu['memoryBytes'] is not None:
                            sample['system/gpu0_memory_bytes'] = gpu['memoryBytes']
                with self._lock:
                    if self._done.is_set():
                        return
                    if sample:
                        self._append({'_step': max(self._step - 1, 0), '_time': time.time(), **sample})
                    self._write_meta()
            except Exception:  # Observation must never break the training process.
                pass

    def log(self, data, step=None):
        """Record numeric metrics. Without ``step``, each call advances by one."""
        values = {str(k): _number(k, v) for k, v in data.items()}
        if any(k.startswith('_') for k in values):
            raise ValueError('Metric names cannot start with "_".')
        with self._lock:
            if self._done.is_set():
                raise RuntimeError('This run is already finished.')
            current = self._step if step is None else int(step)
            self._append({'_step': current, '_time': time.time(), **values})
            self._step = current + 1
            self.summary.update(values)

    def finish(self, status='finished'):
        with self._lock:
            if self._done.is_set() or os.getpid() != self._pid:  # A forked child must not close its parent's run.
                return
            self._done.set()
            self._meta.update(status=status, finishedAt=time.time())
            self._write_meta()
            self._metrics.close()
        if self in _active:
            _active.remove(self)

    def __enter__(self):
        return self

    def __exit__(self, kind, *exc):
        self.finish('finished' if kind is None else 'failed')
        return False


def _finish_all(status='finished'):
    for run in list(_active):
        run.finish(status)


def _install_hooks():
    global _hooked
    if _hooked:
        return
    _hooked = True
    previous = sys.excepthook

    def excepthook(*error):
        _finish_all('failed')
        previous(*error)
    sys.excepthook = excepthook
    atexit.register(_finish_all)


def init(project='default', name=None, config=None, directory=None, system_metrics=True):
    """Start a run. It is finished automatically at interpreter exit (as failed after an uncaught error)."""
    _install_hooks()
    run = Run(project, name, config, directory, system_metrics)
    _active.append(run)
    return run


def log(data, step=None):
    if not _active:
        raise RuntimeError('Call mlmonitor.init() before mlmonitor.log().')
    _active[-1].log(data, step)


def finish(status='finished'):
    if _active:
        _active[-1].finish(status)


def _read_meta(path):
    try:
        meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
        if meta['status'] == 'running' and time.time() - meta['updatedAt'] > STALE_AFTER_S:
            meta['status'] = 'crashed'
        return meta if meta['id'] == path.name else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def list_runs(directory=None, limit=200):
    root = runs_root(directory)
    names = sorted((p.name for p in root.iterdir() if _RUN_ID.fullmatch(p.name)), reverse=True) if root.is_dir() else []
    runs = [meta for meta in (_read_meta(root / name) for name in names[:limit]) if meta]
    keys = ('id', 'project', 'name', 'status', 'createdAt', 'updatedAt', 'finishedAt')
    return {'directory': str(root), 'total': len(names), 'runs': [{k: run.get(k) for k in keys} for run in runs]}


def _thin(points, limit):
    if len(points) <= limit:
        return points
    stride = (len(points) - 1) / (limit - 1)
    return [points[round(i * stride)] for i in range(limit)]


def show_runs(ids, directory=None, points=600):
    if not 1 <= len(ids) <= MAX_RUNS_PER_SHOW:
        raise AnalysisError(f'Choose between 1 and {MAX_RUNS_PER_SHOW} runs.')
    points = min(max(points, 2), 5000)
    result = []
    for run_id in ids:
        path = runs_root(directory) / run_id
        meta = _read_meta(path) if _RUN_ID.fullmatch(run_id) else None
        if meta is None:
            raise AnalysisError(f'Run not found: {run_id}')
        series = {}
        try:
            with open(path / 'metrics.jsonl', encoding='utf-8') as lines:
                for line in lines:
                    try:
                        record = json.loads(line)
                        step = record['_step']
                    except (ValueError, KeyError, TypeError):
                        continue  # A line still being written.
                    for key, value in record.items():
                        if key.startswith('_') or not (isinstance(value, (int, float)) or value in _NON_FINITE):
                            continue
                        if key in series or len(series) < MAX_KEYS:
                            series.setdefault(key, {})[step] = value  # The latest value for a step wins.
        except OSError:
            pass
        # A killed or running process has no final summary on disk; rebuild it from the metric log.
        summary = {**meta.get('summary', {}), **{k: v[max(v)] for k, v in series.items() if not k.startswith('system/')}}
        result.append({**meta, 'summary': summary, 'series': {k: _thin(sorted(v.items()), points) for k, v in series.items()}})
    return {'directory': str(runs_root(directory)), 'runs': result}
