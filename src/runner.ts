import { spawn } from 'node:child_process';
import { delimiter } from 'node:path';

export interface AnalyzerOptions {
  pythonPath: string; analyzerRoot: string; args: string[];
  signal?: AbortSignal; timeoutMs?: number; maxOutputBytes?: number;
}

/** Runs one bounded, cancellable process. Never invokes a shell. */
export function runAnalyzer<T>(options: AnalyzerOptions): Promise<T> {
  return new Promise((resolve, reject) => {
    if (options.signal?.aborted) { reject(new Error('Analysis cancelled.')); return; }
    const child = spawn(options.pythonPath, ['-m', 'mlmonitor', ...options.args], {
      cwd: options.analyzerRoot,
      env: { ...process.env, PYTHONPATH: [options.analyzerRoot, process.env.PYTHONPATH].filter(Boolean).join(delimiter), PYTHONUNBUFFERED: '1' },
      windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    });
    const chunks: Buffer[] = [];
    let size = 0, stderr = '', failure: Error | undefined, finished = false;
    let forceKill: NodeJS.Timeout | undefined;
    const stop = (error: Error) => {
      if (finished || failure) return;
      failure = error;
      child.kill('SIGTERM');
      forceKill = setTimeout(() => child.kill('SIGKILL'), 1000);
      forceKill.unref();
    };
    const abort = () => stop(new Error('Analysis cancelled.'));
    const timeout = setTimeout(() => stop(new Error('Analysis timed out. Increase MLMonitor: Timeout Seconds or use a smaller model.')), options.timeoutMs ?? 180000);
    options.signal?.addEventListener('abort', abort, { once: true });
    const cleanup = () => {
      finished = true; clearTimeout(timeout); if (forceKill) clearTimeout(forceKill);
      options.signal?.removeEventListener('abort', abort);
    };
    child.stdout.on('data', (chunk: Buffer) => {
      size += chunk.length;
      if (size > (options.maxOutputBytes ?? 64 * 1024 * 1024)) {
        stop(new Error('Analysis output exceeded the configured limit. Increase MLMonitor: Max Output Mb.'));
      } else if (!failure) chunks.push(chunk);
    });
    child.stderr.on('data', (chunk: Buffer) => { stderr = (stderr + chunk.toString('utf8')).slice(-16000); });
    child.on('error', (error: NodeJS.ErrnoException) => {
      cleanup(); reject(new Error(error.code === 'ENOENT'
        ? `Python executable "${options.pythonPath}" was not found. Set mlmonitor.pythonPath to a Python 3.10+ interpreter.`
        : `Unable to start Python: ${error.message}`));
    });
    child.on('close', code => {
      if (finished) return;
      cleanup();
      if (failure) { reject(failure); return; }
      const stdout = Buffer.concat(chunks).toString('utf8').trim();
      let parsed: unknown;
      try { parsed = JSON.parse(stdout); } catch {
        if (code !== 0) {
          // CLI diagnostics precede a final structured error on stderr.
          try {
            const diagnostic = JSON.parse(stderr.trim().split('\n').at(-1) ?? '');
            if (typeof diagnostic?.error === 'string') { reject(new Error(diagnostic.error)); return; }
          } catch { /* Preserve raw diagnostics from an unexpected process failure. */ }
        }
        reject(new Error(`Analyzer ${code ? `exited (${code})` : 'returned invalid JSON'}.${stderr ? `\n${stderr}` : ''}`)); return;
      }
      const message = parsed && typeof parsed === 'object' && 'error' in parsed ? String((parsed as { error: unknown }).error) : undefined;
      if (code !== 0 || message) { reject(new Error(message || stderr || `Analyzer exited with status ${code}.`)); return; }
      resolve(parsed as T);
    });
  });
}
