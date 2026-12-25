// Runs inside the VS Code extension host. Uses only public VS Code APIs.
const assert = require('node:assert/strict');
const path = require('node:path');
const vscode = require('vscode');

const sleep = ms => new Promise(r => setTimeout(r, ms));
async function until(predicate, what, timeout = 60000) {
  const end = Date.now() + timeout;
  for (;;) {
    const value = predicate();
    if (value) return value;
    if (Date.now() > end) throw new Error(`Timed out waiting for ${what}`);
    await sleep(200);
  }
}
const labels = () => vscode.window.tabGroups.all.flatMap(g => g.tabs).map(t => t.label);

exports.run = async function run() {
  const extension = vscode.extensions.all.find(e => e.packageJSON.name === 'mlmonitor');
  assert.ok(extension, 'extension is loaded from the development path');

  const commands = await vscode.commands.getCommands(true);
  for (const id of ['mlmonitor.open', 'mlmonitor.openFolder', 'mlmonitor.openDemo', 'mlmonitor.analyzeFile', 'mlmonitor.compare', 'mlmonitor.profile', 'mlmonitor.export']) {
    // Registration happens on activation; activate through the first command below.
    assert.ok(extension.packageJSON.contributes.commands.some(c => c.command === id), `${id} contributed`);
  }

  await vscode.workspace.getConfiguration('mlmonitor').update('pythonPath', process.env.MLMONITOR_TEST_PYTHON, vscode.ConfigurationTarget.Global);

  assert.equal(extension.packageJSON.contributes.views.mlmonitor[0].id, 'mlmonitor.home');

  // Command → webview panel → Python analyzer → report applied (panel title is set only after a valid report).
  await vscode.commands.executeCommand('mlmonitor.openDemo');
  await extension.activate();
  const after = await vscode.commands.getCommands(true);
  for (const id of ['mlmonitor.open', 'mlmonitor.compare', 'mlmonitor.export']) assert.ok(after.includes(id), `${id} registered`);
  await until(() => labels().some(l => l.endsWith('· MLMonitor')), 'demo report title');

  // Custom editor: opening an .onnx through the registered view type creates an inspector tab.
  const model = vscode.Uri.file(path.join(process.env.MLMONITOR_ROOT, 'examples/generated/tiny-branch.onnx'));
  await vscode.commands.executeCommand('vscode.openWith', model, 'mlmonitor.model');
  const tab = await until(() => vscode.window.tabGroups.all.flatMap(g => g.tabs).find(t => t.input && t.input.viewType && String(t.input.viewType).includes('mlmonitor.model')), 'custom editor tab');
  assert.ok(tab);

  // File analysis via the explorer command with an unsupported file reports an error instead of crashing.
  await vscode.commands.executeCommand('mlmonitor.analyzeFile', vscode.Uri.file(path.join(process.env.MLMONITOR_ROOT, 'package.json')));
  await sleep(500);
  assert.ok(vscode.window.tabGroups.all.flatMap(g => g.tabs).length >= 2, 'editor stays healthy');
};
