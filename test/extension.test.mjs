import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { runInNewContext } from 'node:vm';
import { createRequire } from 'node:module';
import { resolve, join } from 'node:path';
import { mkdtemp, rm, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';

const require = createRequire(import.meta.url);
const root = resolve('.');
const temporary = await mkdtemp(join(tmpdir(), 'mlmonitor-host-'));
test.after(() => rm(temporary, { recursive: true, force: true }));

test('extension host runs demo → neuron → export and reports errors through the protocol', async () => {
  const commands = new Map();
  const panels = [];
  const subscriptions = [];
  const disposable = { dispose() {} };
  const uri = path => ({ fsPath: path, scheme: 'file', toString: () => `file://${path}` });
  const vscode = {
    Uri: { file: uri, joinPath: (base, ...parts) => uri(join(base.fsPath, ...parts)) },
    ViewColumn: { Active: 1 },
    commands: {
      registerCommand: (name, callback) => { commands.set(name, callback); return disposable; },
      executeCommand: async () => {},
    },
    workspace: {
      isTrusted: true,
      getConfiguration: () => ({ get: (_key, fallback) => fallback }),
      fs: { writeFile: async (target, data) => { const { writeFile } = await import('node:fs/promises'); await writeFile(target.fsPath, data); } },
    },
    window: {
      registerCustomEditorProvider: () => disposable,
      registerTreeDataProvider: () => disposable,
      showInformationMessage: async () => {},
      showSaveDialog: async () => uri(join(temporary, 'report.json')),
      createWebviewPanel: () => {
        const listeners = {};
        const messages = [];
        const panel = {
          active: true, title: '', messages, listeners,
          webview: {
            options: {}, html: '', cspSource: 'vscode-webview:',
            asWebviewUri: resource => resource.toString(),
            onDidReceiveMessage: callback => { listeners.message = callback; return disposable; },
            postMessage: async message => { messages.push(message); return true; },
          },
          onDidChangeViewState: () => disposable,
          onDidDispose: callback => { listeners.dispose = callback; return disposable; },
          reveal() {},
        };
        panels.push(panel); return panel;
      },
    },
  };
  const result = await build({ entryPoints: ['src/extension.ts'], bundle: true, platform: 'node', format: 'cjs', external: ['vscode'], write: false, logLevel: 'silent' });
  const module = { exports: {} };
  runInNewContext(result.outputFiles[0].text, { module, exports: module.exports, require: name => name === 'vscode' ? vscode : require(name), Buffer, process, setTimeout, clearTimeout, AbortController, console });
  module.exports.activate({ subscriptions, extensionPath: root, extensionUri: uri(root), globalStorageUri: uri(temporary) });
  assert.ok(commands.has('mlmonitor.openDemo'));
  commands.get('mlmonitor.openDemo')();
  const panel = panels[0];
  assert.match(panel.webview.html, /default-src 'none'/);
  assert.match(panel.webview.html, /script-src 'nonce-/);
  assert.equal(panel.messages.length, 0, 'waits for webview ready');
  panel.listeners.message({ type: 'ready' });
  const waitFor = async predicate => {
    const deadline = Date.now() + 15000;
    while (Date.now() < deadline) { const match = panel.messages.find(predicate); if (match) return match; await new Promise(resolve => setTimeout(resolve, 30)); }
    assert.fail(`Expected host message. Received: ${JSON.stringify(panel.messages)}`);
  };
  const report = (await waitFor(message => message.type === 'report')).report;
  assert.equal(report.schemaVersion, '1.0');
  assert.ok(report.summary.parameters > 0);
  assert.ok(report.nodes.length > 0);
  panel.listeners.message({ type: 'neuron', nodeId: report.nodes.find(node => node.weights?.length)?.id, index: 0 });
  const neuron = await waitFor(message => message.type === 'neuron');
  assert.ok(neuron.result.weights.count > 0);
  panel.listeners.message({ type: 'export' });
  await new Promise(resolve => setTimeout(resolve, 50));
  const exported = JSON.parse(await readFile(join(temporary, 'report.json'), 'utf8'));
  assert.equal(exported.summary.parameters, report.summary.parameters);
  commands.get('mlmonitor.profile')();
  await waitFor(message => message.type === 'navigate' && message.tab === 'compute');
  panel.listeners.message({ type: 'profile', provider: 'CPUExecutionProvider', iterations: 20, shapes: {} });
  await waitFor(message => message.type === 'error' && /requires a supported ONNX/.test(message.message));
  panel.listeners.dispose();
});
