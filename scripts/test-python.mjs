import { spawn } from 'node:child_process';
import { delimiter, resolve, join } from 'node:path';
const python = process.env.MLMONITOR_PYTHON || (process.env.VIRTUAL_ENV ? join(process.env.VIRTUAL_ENV, process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python') : 'python3');
const child = spawn(python, ['-m', 'unittest', 'discover', '-s', 'analyzer/tests', '-v'], {
  stdio: 'inherit',
  env: { ...process.env, PYTHONPATH: [resolve('analyzer'), process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
});
child.on('error', error => { console.error(error.message); process.exitCode = 1; });
child.on('close', code => { process.exitCode = code ?? 1; });
