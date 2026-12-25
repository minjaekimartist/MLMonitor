import * as vscode from 'vscode';
import { randomBytes } from 'node:crypto';
import { dirname, join } from 'node:path';
import { homedir } from 'node:os';
import { stat } from 'node:fs/promises';
import { runAnalyzer } from './runner';
import type { AnalysisReport, HostMessage, NeuronInspection, Profile, RunsData, WebviewMessage } from './shared/types';

const modelFilters = { 'ML models': ['onnx', 'pt', 'pth', 'bin', 'safetensors', 'gguf', 'keras', 'h5', 'hdf5', 'tflite', 'pb', 'json', 'mlmodel'] };
const supported = /\.(onnx|pt|pth|bin|safetensors|gguf|keras|h5|hdf5|tflite|pb|mlmodel|mlpackage)$|(?:^|[/\\])config\.json$|\.safetensors\.index\.json$/i;
let current: Inspector | undefined;

export function activate(context: vscode.ExtensionContext): void {
  const create = (uri?: vscode.Uri, demo = false) => {
    const panel = vscode.window.createWebviewPanel('mlmonitor.inspector', 'MLMonitor', vscode.ViewColumn.Active, { enableScripts: true, retainContextWhenHidden: true });
    const inspector = new Inspector(context, panel, uri, demo);
    current = inspector;
    return inspector;
  };
  const command = (id: string, callback: (...args: any[]) => unknown) => context.subscriptions.push(vscode.commands.registerCommand(id, callback));
  command('mlmonitor.open', () => create().chooseModel());
  command('mlmonitor.openPackage', () => create().chooseModel(true));
  command('mlmonitor.openFolder', () => create().chooseModel(true));
  command('mlmonitor.openDemo', () => create(undefined, true));
  command('mlmonitor.analyzeFile', (uri?: vscode.Uri) => {
    const target = uri ?? vscode.window.activeTextEditor?.document.uri;
    if (target) create(target);
    else void create().chooseModel();
  });
  command('mlmonitor.compare', () => current ? current.chooseModel(false, true) : create().chooseModel());
  command('mlmonitor.profile', () => { const target = current ?? create(); target.openCompute(); });
  command('mlmonitor.export', () => current?.exportReport());
  command('mlmonitor.runs', () => { const target = current ?? create(); target.openRuns(); });
  command('mlmonitor.installPackage', () => installPackage(context));
  // Activity Bar tab: a static list of entry points; the work happens in the editor panel.
  const actions: Array<[string, string, string]> = [
    ['Open model', 'mlmonitor.open', 'file'],
    ['Open model folder', 'mlmonitor.openFolder', 'folder-opened'],
    ['Experiment runs', 'mlmonitor.runs', 'graph-line'],
    ['Compute profiler', 'mlmonitor.profile', 'dashboard'],
    ['Demo model', 'mlmonitor.openDemo', 'beaker'],
    ['Install Python package', 'mlmonitor.installPackage', 'cloud-download'],
  ];
  context.subscriptions.push(vscode.window.registerTreeDataProvider<[string, string, string]>('mlmonitor.home', {
    getChildren: element => element ? [] : actions,
    getTreeItem: ([label, id, icon]) => Object.assign(new vscode.TreeItem(label), { iconPath: new vscode.ThemeIcon(icon), command: { command: id, title: label } }),
  }));
  const provider: vscode.CustomReadonlyEditorProvider = {
    openCustomDocument: uri => ({ uri, dispose() {} }),
    resolveCustomEditor: (document, panel) => { current = new Inspector(context, panel, document.uri); },
  };
  context.subscriptions.push(vscode.window.registerCustomEditorProvider('mlmonitor.model', provider, { webviewOptions: { retainContextWhenHidden: true }, supportsMultipleEditorsPerDocument: false }));
}

class Inspector {
  private report?: AnalysisReport;
  private comparison?: AnalysisReport;
  private file?: vscode.Uri;
  private job?: AbortController;
  private runsJob?: AbortController;
  private ready = false;
  private disposed = false;
  private pending: HostMessage[] = [];
  private disposables: vscode.Disposable[] = [];

  constructor(private context: vscode.ExtensionContext, private panel: vscode.WebviewPanel, private initial?: vscode.Uri, private demo = false) {
    context.subscriptions.push(panel);
    panel.webview.options = { enableScripts: true, localResourceRoots: [vscode.Uri.joinPath(context.extensionUri, 'dist')] };
    panel.webview.html = this.html();
    this.disposables.push(panel.webview.onDidReceiveMessage((message: unknown) => { void this.onMessage(message).catch(error => this.error(error)); }));
    this.disposables.push(panel.onDidChangeViewState(() => { if (panel.active) current = this; }));
    panel.onDidDispose(() => {
      this.disposed = true; this.job?.abort(); this.runsJob?.abort(); this.disposables.forEach(disposable => disposable.dispose());
      if (current === this) current = undefined;
    });
  }

  reveal(): void { this.panel.reveal(); }
  openCompute(): void { this.reveal(); this.post({ type: 'navigate', tab: 'compute' }); }
  openRuns(): void { this.reveal(); this.post({ type: 'navigate', tab: 'runs' }); }
  private post(message: HostMessage): void {
    if (this.disposed) return;
    if (!this.ready) this.pending.push(message);
    else void this.panel.webview.postMessage(message);
  }
  private error(error: unknown): void { this.post({ type: 'error', message: error instanceof Error ? error.message : String(error) }); }

  async chooseModel(packageFolder = false, compare = false): Promise<void> {
    let folder = packageFolder;
    if (compare) {
      const choice = await vscode.window.showQuickPick(['Model file', 'Model directory'], { placeHolder: 'Choose a model to compare' });
      if (!choice) return;
      folder = choice === 'Model directory';
    }
    const chosen = await vscode.window.showOpenDialog({ canSelectMany: false, canSelectFiles: !folder, canSelectFolders: folder, filters: folder ? undefined : modelFilters, openLabel: compare ? 'Compare model' : 'Inspect model', title: folder ? 'Select a Hugging Face, SavedModel, Keras or Core ML model directory' : 'Select a model' });
    if (chosen?.[0]) await this.load(chosen[0], compare);
  }

  private async run<T>(args: string[], message: string, accept: (result: T) => void): Promise<void> {
    if (!vscode.workspace.isTrusted) throw new Error('Trust this workspace before launching the local analyzer.');
    this.job?.abort();
    const job = new AbortController(); this.job = job;
    this.post({ type: 'busy', busy: true, message });
    const config = vscode.workspace.getConfiguration('mlmonitor');
    const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));
    try {
      const result = await runAnalyzer<T>({
        pythonPath: configuredPython(config), analyzerRoot: join(this.context.extensionPath, 'analyzer'), args,
        signal: job.signal, timeoutMs: clamp(config.get<number>('timeoutSeconds', 180), 10, 1800) * 1000,
        maxOutputBytes: clamp(config.get<number>('maxOutputMb', 64), 1, 256) * 1024 * 1024,
      });
      if (this.job === job && !this.disposed) accept(result);
    } catch (error) { if (this.job === job && !job.signal.aborted) this.error(error); }
    finally { if (this.job === job) { this.job = undefined; this.post({ type: 'busy', busy: false }); } }
  }

  /** Separate from `run`: refreshing experiments must not cancel a benchmark or show the busy banner. */
  private async loadRuns(ids?: string[]): Promise<void> {
    if (!vscode.workspace.isTrusted) throw new Error('Trust this workspace before launching the local analyzer.');
    this.runsJob?.abort();
    const job = new AbortController(); this.runsJob = job;
    const config = vscode.workspace.getConfiguration('mlmonitor');
    const directory = config.get<string>('runsDirectory', '').trim();
    const where = directory ? ['--dir', directory] : [];
    const call = <T>(args: string[]) => runAnalyzer<T>({ pythonPath: configuredPython(config), analyzerRoot: join(this.context.extensionPath, 'analyzer'), args: [...args, ...where], signal: job.signal, timeoutMs: 30000 });
    try {
      const list = await call<Omit<RunsData, 'details'>>(['runs', 'list']);
      const known = new Set(list.runs.map(run => run.id));
      let chosen = (ids ?? []).filter(id => known.has(id)).slice(0, 8);
      if (ids === undefined && list.runs.length) chosen = [list.runs[0].id];
      const details = chosen.length ? (await call<Pick<RunsData, 'details'> & { runs: RunsData['details'] }>(['runs', 'show', ...chosen])).runs : [];
      if (this.runsJob === job) this.post({ type: 'runs', ...list, details });
    } catch (error) { if (this.runsJob === job && !job.signal.aborted) this.error(error); }
  }

  private async load(uri?: vscode.Uri, compare = false): Promise<void> {
    if (uri && (uri.scheme !== 'file' || (!supported.test(uri.fsPath) && !(await stat(uri.fsPath)).isDirectory()))) throw new Error('Choose a supported local model file or model directory.');
    await this.run<AnalysisReport>(uri ? ['analyze', uri.fsPath] : ['demo'], compare ? 'Analyzing comparison model…' : 'Reading model structure…', report => {
      if (report.schemaVersion !== '1.0' || !Array.isArray(report.nodes) || !report.summary || !report.hardware) throw new Error('Unsupported analyzer report.');
      if (compare && this.report) this.comparison = report;
      else { this.report = report; this.file = uri; this.comparison = undefined; this.panel.title = `${report.model.name} · MLMonitor`; }
      this.publishReport();
    });
  }
  private publishReport(): void { if (this.report) this.post({ type: 'report', report: this.report, comparison: this.comparison }); }

  async exportReport(): Promise<void> {
    if (!this.report) { this.error('Open a model before exporting a report.'); return; }
    const directory = this.file ? vscode.Uri.file(dirname(this.file.fsPath)) : vscode.workspace.workspaceFolders?.[0]?.uri ?? vscode.Uri.file(homedir());
    const target = await vscode.window.showSaveDialog({ title: 'Export MLMonitor analysis', defaultUri: vscode.Uri.joinPath(directory, `${this.report.model.name.replace(/[^a-zA-Z0-9_.-]/g, '_')}.mlmonitor.json`), filters: { 'MLMonitor JSON report': ['json'] } });
    if (!target) return;
    await vscode.workspace.fs.writeFile(target, Buffer.from(JSON.stringify({ ...this.report, ...(this.comparison ? { comparison: this.comparison } : {}) }, null, 2), 'utf8'));
    void vscode.window.showInformationMessage('MLMonitor report exported.');
  }

  private async onMessage(raw: unknown): Promise<void> {
    if (!raw || typeof raw !== 'object' || !('type' in raw) || typeof raw.type !== 'string') return;
    const message = raw as WebviewMessage;
    switch (message.type) {
      case 'ready':
        if (this.ready) return;
        this.ready = true; this.pending.splice(0).forEach(item => this.post(item));
        this.post({ type: 'settings', pythonPath: configuredPython(vscode.workspace.getConfiguration('mlmonitor')) });
        if (this.initial) await this.load(this.initial);
        else if (this.demo) await this.load();
        return;
      case 'open': await this.chooseModel(); return;
      case 'openFolder': await this.chooseModel(true); return;
      case 'demo': await this.load(); return;
      case 'runs': await this.loadRuns(Array.isArray(message.ids) ? message.ids.filter(id => typeof id === 'string' && /^\d{8}-\d{6}-[0-9a-f]{6}$/.test(id)) : undefined); return;
      case 'installPackage': await installPackage(this.context); return;
      case 'compare': if (this.report) await this.chooseModel(false, true); return;
      case 'clearComparison': this.comparison = undefined; this.publishReport(); return;
      case 'export': await this.exportReport(); return;
      case 'settings': await vscode.commands.executeCommand('workbench.action.openSettings', 'mlmonitor'); return;
      case 'cancel': this.job?.abort(); this.job = undefined; this.post({ type: 'busy', busy: false }); return;
      case 'profile': {
        if (!this.file || !this.report?.capabilities.profiling) throw new Error('Runtime profiling requires a supported ONNX model.');
        if (typeof message.provider !== 'string' || !(this.report.capabilities.profileProviders?.map(item => item.provider) ?? this.report.hardware.providers).includes(message.provider)) throw new Error('Choose an available execution provider.');
        if (!Number.isInteger(message.iterations) || message.iterations < 1 || message.iterations > 200) throw new Error('Profile iterations must be between 1 and 200.');
        const deviceId = message.deviceId ?? 0;
        const allowCpuFallback = message.allowCpuFallback ?? true;
        if (!Number.isInteger(deviceId) || deviceId < 0 || deviceId > 1023) throw new Error('Device ID must be an integer from 0 to 1023.');
        if (typeof allowCpuFallback !== 'boolean') throw new Error('CPU fallback must be enabled or disabled.');
        if (!message.shapes || typeof message.shapes !== 'object' || Array.isArray(message.shapes)) throw new Error('Input shapes must be a JSON object.');
        for (const shape of Object.values(message.shapes)) if (!Array.isArray(shape) || shape.length > 16 || shape.some(dimension => !Number.isSafeInteger(dimension) || dimension <= 0)) throw new Error('Input shapes must contain positive integer dimensions.');
        await this.run<Profile>(['profile', this.file.fsPath, '--provider', message.provider, '--iterations', String(message.iterations), '--shapes', JSON.stringify(message.shapes), '--device-id', String(deviceId), ...(!allowCpuFallback ? ['--no-cpu-fallback'] : [])], 'Running inference with synthetic inputs…', profile => { if (this.report) { this.report.profile = profile; this.publishReport(); } });
        return;
      }
      case 'neuron': {
        if (!this.report?.capabilities.neuronInspection) throw new Error('Weight inspection is unavailable for this format.');
        if (typeof message.nodeId !== 'string' || !this.report.nodes.some(node => node.id === message.nodeId) || !Number.isSafeInteger(message.index) || message.index < 0) throw new Error('Choose a layer and a nonnegative neuron or channel index.');
        await this.run<NeuronInspection>(['neuron', this.file?.fsPath ?? 'demo', '--node', message.nodeId, '--index', String(message.index)], 'Inspecting weights…', result => this.post({ type: 'neuron', result }));
        return;
      }
    }
  }

  private html(): string {
    const nonce = randomBytes(24).toString('base64');
    const webview = this.panel.webview;
    const script = webview.asWebviewUri(vscode.Uri.joinPath(this.context.extensionUri, 'dist', 'webview.js'));
    const style = webview.asWebviewUri(vscode.Uri.joinPath(this.context.extensionUri, 'dist', 'webview.css'));
    return `<!doctype html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${webview.cspSource} data:; style-src ${webview.cspSource}; script-src 'nonce-${nonce}';"><title>MLMonitor</title><link href="${style}" rel="stylesheet"></head><body><div id="app"></div><script nonce="${nonce}" src="${script}"></script></body></html>`;
  }
}

/** Installs the Python package shipped inside the extension, so training scripts can `import mlmonitor`. */
async function installPackage(context: vscode.ExtensionContext): Promise<void> {
  if (!vscode.workspace.isTrusted) { void vscode.window.showWarningMessage('Trust this workspace before installing the MLMonitor Python package.'); return; }
  const python = configuredPython(vscode.workspace.getConfiguration('mlmonitor'));
  const confirm = await vscode.window.showInformationMessage(`Install the bundled mlmonitor package into "${python}" with pip?`, { modal: true }, 'Install');
  if (confirm !== 'Install') return;
  // ProcessExecution passes arguments without a shell, so paths need no quoting.
  const task = new vscode.Task({ type: 'mlmonitor' }, vscode.TaskScope.Global, 'Install Python package', 'MLMonitor', new vscode.ProcessExecution(python, ['-m', 'pip', 'install', '--upgrade', join(context.extensionPath, 'analyzer')]));
  await vscode.tasks.executeTask(task);
}

/** The manifest default is `python3`, which does not exist on Windows; there the launcher is `python`. */
function configuredPython(config: vscode.WorkspaceConfiguration): string {
  const value = config.get<string>('pythonPath', 'python3');
  return value === 'python3' && process.platform === 'win32' ? 'python' : value;
}
