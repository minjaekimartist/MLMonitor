import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from mlmonitor import tracking
from mlmonitor.common import AnalysisError

ANALYZER = Path(__file__).resolve().parents[1]


class TrackingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name

    def start(self, **options):
        run = tracking.init(directory=self.directory, system_metrics=False, **options)
        self.addCleanup(run.finish)
        return run

    def show(self, run, **options):
        return tracking.show_runs([run.id], self.directory, **options)['runs'][0]

    def test_log_and_read_back(self):
        with self.start(project='p', name='n', config={'lr': 0.1, 'path': Path('x')}) as run:
            run.log({'loss': 2.0})
            run.log({'loss': 1.0, 'acc': 0.5})
            run.log({'loss': float('nan')}, step=10)
        shown = self.show(run)
        self.assertEqual(shown['status'], 'finished')
        self.assertEqual(shown['config'], {'lr': 0.1, 'path': 'x'})
        self.assertEqual(shown['series']['loss'], [(0, 2.0), (1, 1.0), (10, 'NaN')])
        self.assertEqual(shown['summary'], {'loss': 'NaN', 'acc': 0.5})
        self.assertEqual(tracking.list_runs(self.directory)['runs'][0]['name'], 'n')

    def test_rejects_bad_input(self):
        run = self.start()
        with self.assertRaises(TypeError):
            run.log({'note': 'text'})
        with self.assertRaises(ValueError):
            run.log({'_step': 1})
        run.finish()
        with self.assertRaises(RuntimeError):
            run.log({'loss': 1})
        with self.assertRaises(AnalysisError):
            tracking.show_runs(['../../etc'], self.directory)

    def test_downsampling_keeps_ends_and_partial_lines_are_skipped(self):
        run = self.start()
        for i in range(1000):
            run.log({'x': i})
        with open(run.path / 'metrics.jsonl', 'a') as handle:
            handle.write('{"_step": 10')
        series = self.show(run, points=50)['series']['x']
        self.assertEqual((len(series), series[0], series[-1]), (50, (0, 0), (999, 999)))

    def test_silent_running_run_reads_as_crashed(self):
        run = self.start()
        run._done.set()  # stop heartbeats, as a killed process would
        run._thread.join()
        run._metrics.close()  # Windows cannot delete the temporary directory while this is open.
        meta = json.loads((run.path / 'meta.json').read_text())
        meta['updatedAt'] = time.time() - tracking.STALE_AFTER_S - 1
        (run.path / 'meta.json').write_text(json.dumps(meta))
        self.assertEqual(self.show(run)['status'], 'crashed')

    def script(self, body):
        env = {**os.environ, 'PYTHONPATH': str(ANALYZER), 'MLMONITOR_DIR': self.directory}
        code = 'import mlmonitor\nmlmonitor.init(system_metrics=False)\nmlmonitor.log({"a": 1})\n' + body
        subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, timeout=60)
        listed = subprocess.run([sys.executable, '-m', 'mlmonitor', 'runs', 'list'], env=env, capture_output=True, text=True, timeout=60)
        return json.loads(listed.stdout)['runs'][0]['status']

    def test_exit_status_without_explicit_finish(self):
        self.assertEqual(self.script(''), 'finished')

    def test_uncaught_error_marks_failed(self):
        time.sleep(1)
        self.assertEqual(self.script('raise ValueError("boom")'), 'failed')


if __name__ == '__main__':
    unittest.main()
