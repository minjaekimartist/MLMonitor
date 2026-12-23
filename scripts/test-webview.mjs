/** Smoke test for the real bundle under the webview's strict Content Security Policy.
 * Run after npm run build. Uses the demo backend; no optional ML dependencies required.
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir } from 'node:fs/promises';
import { chromium } from '@playwright/test';

const port = Number(process.env.MLMONITOR_TEST_PORT || 4176);
const origin = `http://127.0.0.1:${port}`;
const server = spawn(process.execPath, ['scripts/preview.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: ['ignore', 'pipe', 'pipe'] });
let browser;
try {
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Preview server did not start')), 10000);
    server.once('error', reject);
    server.stdout.on('data', data => { if (String(data).includes('MLMonitor preview:')) { clearTimeout(timer); resolve(); } });
    server.once('exit', code => reject(new Error(`Preview server exited: ${code}`)));
  });
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.goto(origin);
  await page.evaluate(() => { window.testCspViolations = []; document.addEventListener('securitypolicyviolation', e => window.testCspViolations.push(`${e.violatedDirective}: ${e.blockedURI}`)); });
  await mkdir('artifacts', { recursive: true });
  await page.screenshot({ path: 'artifacts/welcome.png', fullPage: true });
  const responsePromise = page.waitForResponse(response => response.url() === `${origin}/api` && response.request().postDataJSON().type === 'demo');
  await page.getByRole('button', { name: 'Explore the demo', exact: true }).click();
  const demoResponse = await responsePromise;
  const demo = (await demoResponse.json()).report;
  await page.getByRole('heading', { name: 'Architecture at a glance' }).waitFor();
  assert.equal(await page.locator('.node-item').count(), demo.nodes.length);
  assert.equal(await page.locator('.metric-value').first().textContent(), '101.8K');
  await page.screenshot({ path: 'artifacts/webview-overview.png', fullPage: true });
  await page.getByRole('button', { name: 'Inspect unit', exact: true }).click();
  await page.locator('.weight-heatmap').waitFor();
  assert.ok(await page.locator('.heat-cell').count() > 0, 'Neuron sample rendered');
  await page.getByRole('button', { name: 'Graph', exact: true }).click();
  assert.equal(await page.locator('.graph-edge').count(), demo.edges.length);
  await page.locator('.graph-node').last().focus();
  await page.keyboard.press('Enter');
  assert.equal(await page.locator('.inspector-heading h2').textContent(), demo.nodes.at(-1).name);
  await page.getByRole('button', { name: 'Layers', exact: true }).click();
  await page.getByRole('searchbox').fill('Gemm');
  assert.equal(await page.locator('.data-table tbody tr').count(), 2, 'Layer search filters table');
  await page.getByRole('searchbox').fill('no-such-layer');
  assert.equal(await page.locator('.node-item').count(), 0);
  await page.getByRole('searchbox').fill('');

  // A known branching fixture verifies every edge is drawn, including fan-out/fan-in.
  const branched = structuredClone(demo);
  branched.model.path = 'test-branch-fixture';
  branched.edges = [
    { source: branched.nodes[0].id, target: branched.nodes[1].id, tensor: 'branch-a' },
    { source: branched.nodes[0].id, target: branched.nodes[2].id, tensor: 'branch-b' },
    { source: branched.nodes[1].id, target: branched.nodes[3].id, tensor: 'merge-a' },
    { source: branched.nodes[2].id, target: branched.nodes[3].id, tensor: 'merge-b' },
  ];
  branched.nodes[0].name = '<img src=x onerror="window.injected=true">';
  await page.evaluate(report => window.postMessage({ type: 'report', report }, '*'), branched);
  await page.getByRole('button', { name: 'Graph', exact: true }).click();
  assert.equal(await page.locator('.graph-edge').count(), 4);
  assert.equal(await page.locator('img').count(), 0, 'Model metadata is rendered as text');
  assert.equal(await page.evaluate(() => window.injected), undefined);
  const centers = await page.locator('.graph-node').evaluateAll(nodes => nodes.map(n => n.getAttribute('transform')));
  assert.equal(new Set(centers).size, branched.nodes.length, 'Branch nodes have unique positions');
  await page.screenshot({ path: 'artifacts/webview-graph.png', fullPage: true });

  // Large graphs are windowed: a layer beyond the first window must be reachable.
  const large = structuredClone(demo);
  large.model.path = 'test-large-chain'; large.model.name = 'Large chain fixture';
  large.nodes = Array.from({ length: 300 }, (_, i) => ({ ...structuredClone(demo.nodes[0]), id: `n${i}`, name: `layer-${i}` }));
  large.edges = large.nodes.slice(1).map((n, i) => ({ source: `n${i}`, target: n.id, tensor: `t${i}` }));
  await page.evaluate(report => window.postMessage({ type: 'report', report }, '*'), large);
  await page.getByRole('button', { name: 'Graph', exact: true }).click();
  assert.equal(await page.locator('.graph-node').count(), 120);
  assert.match(await page.locator('.graph-limit').textContent(), /1–120 of 300/);
  await page.getByRole('button', { name: 'Next', exact: true }).click();
  assert.match(await page.locator('.graph-limit').textContent(), /121–240 of 300/);
  await page.getByRole('button', { name: 'Layers', exact: true }).click();
  await page.getByRole('searchbox').fill('layer-290');
  await page.locator('.table-node', { hasText: 'layer-290' }).first().click();
  await page.getByRole('searchbox').fill('');
  await page.getByRole('button', { name: 'Graph', exact: true }).click();
  assert.equal(await page.locator('.graph-node.selected').count(), 1, 'Selected layer outside first window is drawn');
  assert.equal(await page.locator('.graph-node').count(), 120);
  await page.evaluate(({ report, comparison }) => window.postMessage({ type: 'report', report, comparison }, '*'), { report: branched, comparison: demo });
  await page.locator('.comparison').waitFor();
  await page.getByRole('button', { name: 'Clear comparison', exact: true }).click();
  assert.equal(await page.locator('.comparison').count(), 0);
  await page.evaluate(() => window.postMessage({ type: 'navigate', tab: 'compute' }, '*'));
  await page.getByRole('heading', { name: 'Meet the machine' }).waitFor();
  // Native (non-ONNX) profilers advertise their own choices instead of ONNX Runtime providers.
  const native = structuredClone(demo);
  native.model.path = 'test-native-profile'; native.model.name = 'Native profile fixture'; native.model.format = 'Core ML';
  native.capabilities.profiling = true;
  native.capabilities.profileProviders = [{ provider: 'CoreML:CPU_ONLY', label: 'Core ML · CPU only' }, { provider: 'CoreML:ALL', label: 'Core ML · all compute units' }];
  await page.evaluate(report => window.postMessage({ type: 'report', report }, '*'), native);
  await page.getByRole('heading', { name: 'Meet the machine' }).waitFor();
  assert.deepEqual(await page.getByLabel('Execution provider', { exact: true }).locator('option').allTextContents(), ['Core ML · CPU only', 'Core ML · all compute units']);
  assert.equal(await page.getByLabel('GPU device ID', { exact: true }).isDisabled(), true);
  assert.equal(await page.getByRole('checkbox', { name: /Allow CPU fallback/ }).isDisabled(), true, 'ONNX fallback policy does not apply to native profilers');
  // GPU configuration is a protocol fixture; no GPU timing is fabricated by this test.
  const gpu = structuredClone(demo);
  gpu.model.path = 'test-gpu-options'; gpu.model.name = 'GPU protocol fixture'; gpu.capabilities.profiling = true;
  gpu.hardware.providers = ['CPUExecutionProvider', 'CUDAExecutionProvider', 'MIGraphXExecutionProvider'];
  gpu.hardware.backends = [
    { id: 'cuda', label: 'NVIDIA CUDA', provider: 'CUDAExecutionProvider', available: true, detail: 'Test runtime fixture' },
    { id: 'rocm', label: 'AMD ROCm · MIGraphX', provider: 'MIGraphXExecutionProvider', available: true, detail: 'Test runtime fixture' },
  ];
  gpu.hardware.devices = [{ id: '2', name: 'Test NVIDIA GPU', vendor: 'NVIDIA', backend: 'CUDA', memoryBytes: 24 * 1024 ** 3, driver: 'test', source: 'fixture' }];
  await page.evaluate(report => window.postMessage({ type: 'report', report }, '*'), gpu);
  await page.getByRole('heading', { name: 'GPU inventory', exact: true }).waitFor();
  assert.equal(await page.getByLabel('GPU device ID', { exact: true }).isDisabled(), true);
  await page.getByLabel('Execution provider', { exact: true }).selectOption('CUDAExecutionProvider');
  await page.getByLabel('GPU device ID', { exact: true }).fill('2');
  await page.getByRole('checkbox', { name: /Allow CPU fallback/ }).uncheck();
  let submitted;
  await page.route(`${origin}/api`, async route => {
    const request = route.request().postDataJSON();
    if (request.type !== 'profile') { await route.continue(); return; }
    submitted = request;
    const report = structuredClone(gpu);
    report.profile = { provider: request.provider, deviceId: request.deviceId, allowCpuFallback: request.allowCpuFallback,
      iterations: 20, warmup: 3, latencyMs: { mean: 1, median: 1, p95: 1, min: 1, max: 1 }, throughput: 1000,
      inputShapes: request.shapes, nodes: [], notes: ['Test protocol fixture; these are not hardware measurements.'],
      telemetry: { intervalMs: 250, durationMs: 1000, samples: 4, peakRssBytes: 1048576, notes: ['fixture'], cpuProcessPercent: { mean: 50, max: 80 }, gpu: { source: 'fixture', samples: 4, utilizationPercent: { mean: 60, max: 90 }, memoryUsedBytes: { max: 2097152 } } },
      placement: { requestedProvider: request.provider, observedProviders: [request.provider], cpuFallback: false, verified: true } };
    await route.fulfill({ contentType: 'application/json', body: JSON.stringify({ type: 'report', report }) });
  });
  await page.getByRole('button', { name: 'Run benchmark', exact: true }).click();
  await page.getByRole('heading', { name: 'Execution placement', exact: true }).waitFor();
  assert.equal(await page.getByRole('heading', { name: 'Resource use during measured runs' }).count(), 1);
  assert.equal(submitted.deviceId, 2);
  assert.equal(submitted.allowCpuFallback, false);
  assert.equal(submitted.provider, 'CUDAExecutionProvider');
  assert.equal(await page.getByLabel('GPU device ID', { exact: true }).inputValue(), '2');
  assert.equal(await page.getByRole('checkbox', { name: /Allow CPU fallback/ }).isChecked(), false);
  await page.screenshot({ path: 'artifacts/webview-compute.png', fullPage: true });
  await page.setViewportSize({ width: 600, height: 900 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth), false, 'Small layout has no page overflow');
  await page.screenshot({ path: 'artifacts/webview-small.png', fullPage: true });
  const hf = structuredClone(demo);
  hf.model.path = 'test-huggingface'; hf.model.format = 'Hugging Face'; hf.model.metadata = { model_type: 'test', hidden_size: 128 };
  hf.inputs = []; hf.outputs = []; hf.edges = []; hf.capabilities.graphAvailable = false; hf.capabilities.profiling = false;
  await page.evaluate(report => window.postMessage({ type: 'report', report }, '*'), hf);
  await page.getByRole('button', { name: 'Overview', exact: true }).click();
  await page.getByRole('heading', { name: 'Architecture metadata', exact: true }).waitFor();
  assert.equal(await page.locator('.graph-node').count(), 0, 'Weights-only HF artifact does not fabricate a forward graph');
  assert.deepEqual(await page.evaluate(() => window.testCspViolations), [], 'Strict CSP has no violations');
  assert.deepEqual(errors, [], 'No browser errors');
  console.log('Webview smoke passed: demo, neuron, graph branches, keyboard, search, comparison, GPU options and placement, HF metadata, responsive layout, metadata escaping, strict CSP.');
} finally {
  await browser?.close();
  server.kill('SIGTERM');
}
