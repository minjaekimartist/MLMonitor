/** Drives the real bundle against the real analyzer (no fixtures injected): benchmark + telemetry, and a large paged graph.
 * Run after npm run build with onnx/onnxruntime installed. */
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '@playwright/test';

const python = process.env.MLMONITOR_PYTHON || 'python3';
const dir = await mkdtemp(join(tmpdir(), 'mlmonitor-real-'));
const made = execFileSync(python, ['scripts/make-test-fixtures.py', dir, '400'], { stdio: ['ignore', 'pipe', 'inherit'] }).toString().trim().split('\n');
const big = made[0];
const native = made.slice(1);
const browser = await chromium.launch({ headless: true });
const servers = [];

async function open(modelPath, port) {
  const server = spawn(process.execPath, ['scripts/preview.mjs'], { env: { ...process.env, PORT: String(port), MLMONITOR_PREVIEW_MODEL: modelPath }, stdio: ['ignore', 'pipe', 'pipe'] });
  servers.push(server);
  await new Promise((resolve, reject) => { const t = setTimeout(() => reject(new Error('preview did not start')), 10000); server.stdout.on('data', d => { if (String(d).includes('MLMonitor preview:')) { clearTimeout(t); resolve(); } }); });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = []; page.on('pageerror', e => errors.push(e.message));
  await page.goto(`http://127.0.0.1:${port}`);
  await page.getByRole('button', { name: 'Open a model', exact: true }).click();
  return { page, errors };
}

try {
  // 1. Real ONNX benchmark: results, telemetry panel and placement come from the actual analyzer.
  {
    const { page, errors } = await open('examples/generated/tiny-branch.onnx', 4181);
    await page.getByRole('heading', { name: 'Architecture at a glance' }).waitFor();
    await page.getByRole('button', { name: 'Compute', exact: true }).click();
    await page.getByLabel('Iterations').fill('5').catch(() => {});
    await page.getByRole('button', { name: 'Run benchmark', exact: true }).click();
    await page.getByRole('heading', { name: 'Measured performance' }).waitFor({ timeout: 60000 });
    await page.getByRole('heading', { name: 'Resource use during measured runs' }).waitFor();
    const text = await page.locator('.profile-results').innerText();
    assert.match(text, /Peak process memory/);
    assert.match(text, /MEDIAN LATENCY/);
    assert.equal(errors.length, 0, errors.join('\n'));
    await page.close();
  }
  // 2. Real 400-node graph: paging, and a layer beyond the first window is reachable from Layers.
  {
    const { page, errors } = await open(big, 4182);
    await page.getByRole('heading', { name: 'Architecture at a glance' }).waitFor();
    await page.getByRole('button', { name: 'Graph', exact: true }).click();
    assert.equal(await page.locator('.graph-node').count(), 120);
    assert.match(await page.locator('.graph-limit').textContent(), /of 400/);
    for (let i = 0; i < 3; i++) await page.getByRole('button', { name: 'Next', exact: true }).click();
    assert.match(await page.locator('.graph-limit').textContent(), /281–400 of 400/);
    assert.equal(await page.getByRole('button', { name: 'Next', exact: true }).isDisabled(), true);
    await page.getByRole('button', { name: 'Layers', exact: true }).click();
    await page.getByRole('searchbox').fill('mm3');
    await page.locator('.table-node', { hasText: /^mm399$/ }).first().click();
    await page.getByRole('searchbox').fill('');
    await page.getByRole('button', { name: 'Graph', exact: true }).click();
    assert.equal(await page.locator('.graph-node.selected').count(), 1);
    assert.equal(errors.length, 0, errors.join('\n'));
    await page.close();
  }
  // 3. Native profilers (Core ML on macOS, TFLite) offer their own provider choices and return real latency + telemetry.
  for (const [i, file] of native.entries()) {
    const { page, errors } = await open(file, 4183 + i);
    await page.getByRole('heading', { name: 'Architecture at a glance' }).waitFor();
    await page.getByRole('button', { name: 'Compute', exact: true }).click();
    const options = await page.getByLabel('Execution provider', { exact: true }).locator('option').allTextContents();
    assert.ok(options.length >= 1 && options.every(o => !/ExecutionProvider/.test(o)), `native provider choices: ${options}`);
    if (file.endsWith('.tflite')) {
      const name = (await page.locator('.shapes-input').inputValue());
      assert.ok(name.length > 2, 'shapes prefilled');
    }
    await page.getByRole('button', { name: 'Run benchmark', exact: true }).click();
    await page.getByRole('heading', { name: 'Measured performance' }).waitFor({ timeout: 60000 });
    await page.getByRole('heading', { name: 'Resource use during measured runs' }).waitFor();
    assert.equal(await page.getByRole('heading', { name: 'Execution placement' }).count(), 0, 'no placement claim for native profilers');
    assert.equal(errors.length, 0, errors.join('\n'));
    await page.close();
  }
  console.log('Real-analyzer UI test passed: ONNX benchmark with telemetry, 400-node paged graph, ' + native.length + ' native profiler flow(s).');
} finally {
  await browser.close();
  servers.forEach(s => s.kill());
  await rm(dir, { recursive: true, force: true });
}
