import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, chmod, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const directory = await mkdtemp(join(tmpdir(), 'mlmonitor-test-'));
await build({ entryPoints: ['src/runner.ts'], outfile: join(directory, 'runner.cjs'), bundle: true, platform: 'node', format: 'cjs', logLevel: 'silent' });
const { runAnalyzer } = createRequire(import.meta.url)(join(directory, 'runner.cjs'));
test.after(async () => rm(directory, { recursive: true, force: true }));
let count = 0;
async function fakeInterpreter(code) {
  const file = join(directory, `python-${count++}`);
  await writeFile(file, `#!${process.execPath}\n${code}\n`);
  await chmod(file, 0o755);
  return file;
}
const run = async (code, options = {}) => runAnalyzer({ pythonPath: await fakeInterpreter(code), analyzerRoot: directory, args: [], ...options });

test('preserves Unicode JSON and sends argument arrays without shell interpretation', async () => {
  const result = await run("process.stdout.write(JSON.stringify({name:'네트워크',args:process.argv.slice(2)}))", { args: ['analyze', 'a $(not-a-command); file.onnx'] });
  assert.equal(result.name, '네트워크');
  assert.deepEqual(result.args, ['-m', 'mlmonitor', 'analyze', 'a $(not-a-command); file.onnx']);
});
test('rejects structured analyzer failures', async () => {
  await assert.rejects(run("process.stdout.write(JSON.stringify({error:'Install onnx'})); process.exitCode=2"), /Install onnx/);
});
test('extracts real CLI stderr errors after framework diagnostics', async () => {
  await assert.rejects(run("process.stderr.write('Framework warning\\n'+JSON.stringify({error:'Missing optional dependency onnx'})+'\\n'); process.exitCode=1"), { message: 'Missing optional dependency onnx' });
});
test('reports a missing interpreter clearly', async () => {
  await assert.rejects(runAnalyzer({ pythonPath: join(directory, 'missing'), analyzerRoot: directory, args: [] }), /Python executable.*not found/);
});
test('rejects invalid JSON with bounded diagnostic output', async () => {
  await assert.rejects(run("process.stderr.write('diagnostic'); process.stdout.write('oops')"), /invalid JSON.*\n.*diagnostic/);
});
test('stops processes that exceed the output limit', async () => {
  await assert.rejects(run("process.stdout.write('x'.repeat(4096));setInterval(()=>{},1000)", { maxOutputBytes: 100 }), /output exceeded/);
});
test('times out a stalled analyzer', async () => {
  await assert.rejects(run('setInterval(()=>{},1000)', { timeoutMs: 150 }), /timed out/);
});
test('cancels active and already-cancelled requests', async () => {
  const controller = new AbortController();
  const promise = run('setInterval(()=>{},1000)', { signal: controller.signal });
  setTimeout(() => controller.abort(), 100);
  await assert.rejects(promise, /cancelled/);
  await assert.rejects(run('console.log("{}")', { signal: controller.signal }), /cancelled/);
});
