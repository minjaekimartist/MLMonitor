import type { AnalysisReport, HostMessage, MetricValue, ModelNode, NeuronInspection, RunDetail, RunsData, Shape, WebviewMessage } from '../src/shared/types';

declare function acquireVsCodeApi(): { postMessage(message: WebviewMessage): void; getState(): SavedState | undefined; setState(state: SavedState): void };
interface SavedState { tab: Tab; selectedId?: string; query?: string; showRuns?: boolean }
type Tab = 'overview' | 'graph' | 'layers' | 'compute';
const vscode = acquireVsCodeApi();
const saved = vscode.getState();
let tab: Tab = saved?.tab ?? 'overview';
let selectedId = saved?.selectedId ?? '';
let query = saved?.query ?? '';
let showRuns = saved?.showRuns ?? false;
let runs: RunsData | undefined;
let runIds: string[] | undefined;
let report: AnalysisReport | undefined;
let comparison: AnalysisReport | undefined;
let neuron: NeuronInspection | undefined;
let busy = false;
let busyMessage = '';
let error = '';
let zoom = 1;
let listLimit = 250;
let graphStart = 0;
const graphWindow = 120;
let profileDraft: { provider: string; iterations: string; deviceId: string; allowCpuFallback: boolean; shapes: string } | undefined;
const app = document.getElementById('app') ?? document.body.appendChild(document.createElement('div'));
app.id = 'app';
const icons: Record<string, string> = { open: '↗', compare: '⇄', export: '↓', close: '×', arrow: '→', graph: '⌘', layers: '▤', compute: '◈', overview: '◫', search: '⌕', plus: '+', minus: '−', check: '✓', settings: '⚙' };

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function append(parent: HTMLElement, ...children: Array<Node | undefined | null>): HTMLElement { children.forEach(child => child && parent.appendChild(child)); return parent; }
function button(label: string, onClick: () => void, className = 'button', icon?: string): HTMLButtonElement {
  const b = el('button', className); b.type = 'button';
  if (icon) { const mark = el('span', 'button-icon', icons[icon] ?? icon); mark.setAttribute('aria-hidden', 'true'); append(b, mark); }
  append(b, el('span', '', label)); b.addEventListener('click', onClick); return b;
}
function badge(text: string, tone = ''): HTMLElement { return el('span', `badge ${tone}`, text); }
function send(message: WebviewMessage): void { vscode.postMessage(message); }
function persist(): void { vscode.setState({ tab, selectedId, query, showRuns }); }
function num(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return 'Unknown';
  if (value >= 1e12) return `${(value / 1e12).toFixed(2)}T`;
  if (value >= 1e9) return `${(value / 1e9).toFixed(2)}B`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}K`;
  return new Intl.NumberFormat('en', { maximumFractionDigits: 2 }).format(value);
}
function bytes(value: number | null | undefined): string {
  if (value == null) return 'Unknown';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']; let u = 0;
  while (value >= 1024 && u < units.length - 1) { value /= 1024; u++; }
  return `${value.toFixed(u ? 1 : 0)} ${units[u]}`;
}
function shape(value: Shape | undefined): string { return value ? `[${value.map(v => v ?? '?').join(' × ')}]` : 'Unknown'; }
function small(value: number): string { return Number.isFinite(value) ? value.toLocaleString('en', { maximumFractionDigits: 5 }) : 'Unknown'; }
function sectionTitle(title: string, eyebrow?: string): HTMLElement { return append(el('div', 'section-heading'), append(el('div'), eyebrow ? el('div', 'eyebrow', eyebrow) : null, el('h2', '', title))); }
function metric(label: string, value: string, detail: string, accent = false): HTMLElement {
  return append(el('div', `metric ${accent ? 'metric-accent' : ''}`), el('div', 'metric-label', label), el('div', 'metric-value', value), el('div', 'metric-detail', detail));
}
function detailRow(label: string, value: string): HTMLElement { return append(el('div', 'detail-row'), el('span', 'muted', label), el('span', 'mono', value)); }
function selectNode(id: string): void {
  selectedId = id; neuron = undefined;
  const index = report?.nodes.findIndex(n => n.id === id) ?? -1;
  if (index >= 0 && (index < graphStart || index >= graphStart + graphWindow)) graphStart = Math.max(0, Math.min(index - Math.floor(graphWindow / 2), report!.nodes.length - graphWindow));
  persist(); render();
}
function setTab(next: Tab): void { tab = next; persist(); render(); }
function matches(node: ModelNode): boolean { return `${node.name} ${node.opType} ${node.id}`.toLowerCase().includes(query.toLowerCase()); }

function render(): void {
  app.replaceChildren();
  append(app, renderHeader());
  if (busy) {
    const status = append(el('div', 'busy-banner'), el('span', 'spinner'), el('span', '', busyMessage || 'Analyzing locally…'), button('Cancel', () => send({ type: 'cancel' }), 'text-button'));
    status.setAttribute('role', 'status'); append(app, status);
  }
  if (error) {
    const alert = append(el('div', 'error-banner'), el('span', '', error), button('Dismiss', () => { error = ''; render(); }, 'text-button'));
    alert.setAttribute('role', 'alert'); append(app, alert);
  }
  if (showRuns) { append(app, renderRuns()); return; }
  if (!report) { append(app, renderWelcome()); return; }
  append(app, renderModelHeader());
  if (comparison) append(app, renderComparison());
  append(app, renderTabs());
  const workspace = el('div', `workspace ${tab === 'compute' ? 'compute-workspace' : ''}`);
  append(workspace, renderSidebar());
  const main = el('main', 'main-content'); main.id = 'main-content';
  if (tab === 'overview') append(main, renderOverview());
  else if (tab === 'graph') append(main, renderGraphPage());
  else if (tab === 'layers') append(main, renderLayers());
  else append(main, renderCompute());
  append(workspace, main);
  if (tab !== 'compute') append(workspace, renderInspector());
  append(app, workspace, renderFooter());
}

function renderHeader(): HTMLElement {
  const header = el('header', 'topbar');
  const brand = append(el('div', 'brand'), el('span', 'brand-mark', 'M'), append(el('div', 'brand-name'), el('span', '', 'ML'), el('span', 'brand-light', 'MONITOR')));
  append(header, brand, append(el('div', 'local-label'), el('i', 'status-dot'), el('span', '', 'LOCAL MODEL INTELLIGENCE')));
  const actions = el('div', 'topbar-actions');
  const open = button('Open model', () => send({ type: 'open' }), 'button button-subtle', 'open'); open.disabled = busy;
  const folder = button('Open folder', () => send({ type: 'openFolder' }), 'button button-subtle', 'layers'); folder.disabled = busy;
  const experiments = button(showRuns ? 'Back to model' : 'Experiments', () => openRuns(!showRuns), 'button button-subtle', 'overview');
  append(actions, open, folder, experiments);
  if (report && !showRuns) {
    const compare = button('Compare', () => send({ type: 'compare' }), 'button button-subtle', 'compare'); compare.disabled = busy;
    const exp = button('Export', () => send({ type: 'export' }), 'button button-subtle', 'export'); exp.disabled = busy;
    append(actions, compare, exp);
  }
  const settings = button('Python settings', () => send({ type: 'settings' }), 'icon-button', 'settings'); settings.title = 'Configure analyzer Python interpreter';
  append(actions, settings); return append(header, actions);
}
function renderWelcome(): HTMLElement {
  const welcome = el('main', 'welcome');
  const hero = el('div', 'welcome-copy');
  append(hero, badge('YOUR MODEL, UNDER THE MICROSCOPE', 'mint'), el('h1', '', 'Understand every layer.\nSee the whole picture.'), el('p', 'welcome-description', 'Explore model architecture, inspect individual neurons, and measure how your model uses the hardware. Everything runs on your machine.'));
  const open = button('Open a model', () => send({ type: 'open' }), 'button button-primary', 'open'); open.disabled = busy;
  const demo = button('Explore the demo', () => send({ type: 'demo' }), 'button button-secondary', 'arrow'); demo.disabled = busy;
  const folder = button('Open model folder', () => send({ type: 'openFolder' }), 'button button-secondary', 'layers'); folder.disabled = busy;
  append(hero, append(el('div', 'welcome-actions'), open, demo, folder), el('p', 'format-note', 'Hugging Face · GGUF · PyTorch · ONNX · Keras · TensorFlow · TFLite · Core ML'));
  const visual = el('div', 'welcome-visual');
  append(visual, append(el('div', 'visual-caption'), el('span', 'eyebrow', 'FROM TENSORS TO UNDERSTANDING'), badge('LOCAL', 'mint')));
  const flow = el('div', 'sample-flow');
  const labels = [['Input', 'Tensor & shape'], ['Linear', 'Weights · bias · MACs'], ['Activation', 'Signal transformation'], ['Output', 'Prediction tensor']];
  labels.forEach(([title, sub], i) => {
    const node = append(el('div', `sample-node ${i === 1 ? 'sample-selected' : ''}`), el('span', 'node-index', `0${i + 1}`), append(el('div'), el('strong', '', title), el('small', '', sub)), el('span', 'sample-dot'));
    append(flow, node); if (i < labels.length - 1) append(flow, el('div', 'sample-connector'));
  });
  append(visual, flow, el('p', 'visual-footnote', 'Structure is inspected. Performance is measured.'));
  append(welcome, append(el('div', 'welcome-hero'), hero, visual));
  const features = el('div', 'welcome-features');
  [['01', 'Explore the architecture', 'Follow tensor connections and inspect shapes, parameters, and operation attributes.'], ['02', 'Look inside a neuron', 'See weight distributions and the exact computation behind supported units.'], ['03', 'Understand the compute', 'Separate static cost estimates from measured latency and runtime provider placement.']].forEach(([index, title, description]) => append(features, append(el('div', 'feature'), el('span', 'feature-index', index), el('h3', '', title), el('p', '', description))));
  return append(welcome, features, el('div', 'welcome-bottom', 'No upload. No account. A dedicated analyzer process keeps the editor responsive.'));
}
function renderModelHeader(): HTMLElement {
  const r = report!;
  const left = append(el('div'), append(el('div', 'model-kicker'), el('span', 'eyebrow', 'MODEL WORKSPACE'), badge(r.model.format)), el('h1', 'model-name', r.model.name));
  const meta = el('div', 'model-meta');
  append(meta, el('span', 'mono model-path', r.model.path), el('span', '', bytes(r.model.fileSizeBytes)), r.model.producer ? el('span', '', r.model.producer) : null);
  append(left, meta);
  return append(el('section', 'model-header'), left, append(el('div', 'model-status'), el('i', 'status-dot'), el('span', '', 'Analysis ready')));
}
function renderComparison(): HTMLElement {
  const r = report!, c = comparison!;
  const panel = el('section', 'comparison');
  append(panel, append(el('div', 'comparison-heading'), append(el('div'), el('span', 'eyebrow', 'COMPARISON'), el('strong', '', `${r.model.name} → ${c.model.name}`)), button('Clear comparison', () => { comparison = undefined; send({ type: 'clearComparison' }); render(); }, 'text-button', 'close')));
  const grid = el('div', 'comparison-grid');
  const data: Array<[string, number | null, number | null, (value: number | null) => string]> = [['Parameters', r.summary.parameters, c.summary.parameters, num], ['Weights', r.summary.weightBytes, c.summary.weightBytes, bytes], ['Est. MACs', r.summary.estimatedMacs, c.summary.estimatedMacs, num], ['Layers / operations', r.summary.nodeCount, c.summary.nodeCount, num]];
  for (const [label, a, b, fmt] of data) {
    const delta = a != null && b != null ? b - a : null;
    append(grid, append(el('div', 'comparison-item'), el('span', 'muted', label), el('strong', 'mono', `${fmt(a)} → ${fmt(b)}`), el('span', 'comparison-delta', delta === null ? 'Delta unknown' : `${delta > 0 ? '+' : delta < 0 ? '−' : ''}${fmt(Math.abs(delta))}${a ? ` (${((delta! / a) * 100).toFixed(1)}%)` : ''}`)));
  }
  return append(panel, grid);
}
function renderTabs(): HTMLElement {
  const nav = el('nav', 'tabs'); nav.setAttribute('aria-label', 'Model views');
  const tabs: Array<[Tab, string]> = [['overview', 'Overview'], ['graph', 'Graph'], ['layers', 'Layers'], ['compute', 'Compute']];
  tabs.forEach(([id, label]) => { const b = button(label, () => setTab(id), `tab ${tab === id ? 'active' : ''}`, id); b.setAttribute('aria-current', tab === id ? 'page' : 'false'); append(nav, b); });
  append(nav, el('span', 'tabs-meta', `${report!.summary.nodeCount.toLocaleString()} operations · ${report!.summary.dtypes.join(' / ') || 'dtype unknown'}`));
  return nav;
}
function renderSidebar(): HTMLElement {
  const sidebar = el('aside', 'sidebar'); sidebar.setAttribute('aria-label', 'Model layers');
  append(sidebar, append(el('div', 'sidebar-heading'), el('h2', '', 'Model explorer'), el('span', 'count-pill', `${report!.nodes.length}`)));
  const searchWrap = el('div', 'search-wrap');
  const search = el('input', 'search-input'); search.type = 'search'; search.placeholder = 'Find a layer or operation'; search.value = query; search.setAttribute('aria-label', 'Find a layer or operation');
  append(searchWrap, el('span', 'search-icon', icons.search), search); append(sidebar, searchWrap);
  const list = el('div', 'node-list');
  const fill = (): void => {
    list.replaceChildren();
    const nodes = report!.nodes.filter(matches);
    append(list, el('div', 'list-caption', query ? `${nodes.length} matching operations` : report!.inputs.length || report!.edges.length ? 'EXECUTION STRUCTURE' : 'STORED TENSOR GROUPS'));
    nodes.slice(0, listLimit).forEach((node, i) => {
      const b = button('', () => selectNode(node.id), `node-item ${selectedId === node.id ? 'selected' : ''}`);
      b.replaceChildren(el('span', 'node-index', String(i + 1).padStart(2, '0')), append(el('span', 'node-label'), el('strong', '', node.name), el('span', 'mono', node.opType)), el('span', `op-dot op-${opKind(node.opType)}`));
      b.setAttribute('aria-pressed', String(selectedId === node.id)); append(list, b);
    });
    if (!nodes.length) append(list, el('div', 'empty-inline', 'No matching layers.'));
    if (nodes.length > listLimit) append(list, button(`Show ${Math.min(250, nodes.length - listLimit)} more`, () => { listLimit += 250; fill(); }, 'text-button show-more'));
  };
  search.addEventListener('input', () => { query = search.value; listLimit = 250; persist(); fill(); if (tab === 'layers') { const content = document.getElementById('layer-table'); if (content) content.replaceWith(renderLayerTable()); } });
  fill(); append(sidebar, list);
  append(sidebar, append(el('div', 'sidebar-bottom'), el('i', 'status-dot'), el('span', '', 'Inspected locally')));
  return sidebar;
}
function opKind(op: string): string { return /conv|gemm|matmul|linear|innerproduct/i.test(op) ? 'weight' : /relu|sigmoid|tanh|softmax|gelu/i.test(op) ? 'activation' : /pool|norm|batch/i.test(op) ? 'transform' : 'other'; }
function renderOverview(): HTMLElement {
  const r = report!, wrap = el('div', 'page overview-page');
  const metrics = el('div', 'metrics-grid');
  append(metrics, metric('PARAMETERS', num(r.summary.parameters), 'Stored tensor elements', true), metric('WEIGHT STORAGE', bytes(r.summary.weightBytes), 'Uncompressed tensor data'), metric('ESTIMATED MACs', num(r.summary.estimatedMacs), 'Static estimate · see coverage'), metric('OPERATIONS', num(r.summary.nodeCount), `${Object.keys(r.summary.opCounts).length} operation types`));
  append(wrap, metrics);
  const graphPanel = el('section', 'panel architecture-panel');
  append(graphPanel, append(sectionTitle('Architecture at a glance', 'FOLLOW THE SIGNAL'), button('Explore graph', () => setTab('graph'), 'text-button', 'arrow')));
  append(graphPanel, renderGraph(20, true)); append(wrap, graphPanel);
  const io = el('div', 'two-columns');
  for (const [title, tensors] of [['Inputs', r.inputs], ['Outputs', r.outputs]] as const) {
    const panel = el('section', 'panel'); append(panel, sectionTitle(title, 'MODEL INTERFACE'));
    if (!tensors.length) append(panel, el('p', 'muted', 'No executable interface is stored in this format.'));
    tensors.forEach(t => append(panel, append(el('div', 'tensor-card'), append(el('div', 'tensor-title'), el('strong', 'mono', t.name), badge(t.dtype)), el('div', 'tensor-shape mono', shape(t.shape))))); append(io, panel);
  }
  append(wrap, io);
  if (r.model.metadata && Object.keys(r.model.metadata).length) {
    const metadata = el('section', 'panel'); append(metadata, sectionTitle('Architecture metadata', 'DECLARED BY THE ARTIFACT'));
    Object.entries(r.model.metadata).slice(0, 64).forEach(([key, value]) => {
      const text = typeof value === 'string' ? value : JSON.stringify(value);
      append(metadata, detailRow(key, (text ?? 'Unknown').slice(0, 2000)));
    });
    append(wrap, metadata);
  }
  const operations = el('section', 'panel'); append(operations, sectionTitle('Operation mix', 'COMPOSITION'));
  const entries = Object.entries(r.summary.opCounts).sort((a, b) => b[1] - a[1]);
  entries.slice(0, 15).forEach(([name, count]) => {
    const track = el('div', 'bar-track'), bar = el('div', 'bar-fill'); bar.style.width = `${100 * count / Math.max(1, r.summary.nodeCount)}%`; append(track, bar);
    append(operations, append(el('div', 'operation-row'), el('span', 'mono', name), track, el('span', 'mono muted', `${count}`)));
  });
  if (entries.length > 15) append(operations, el('p', 'muted', `Showing the 15 most frequent of ${entries.length} operation types.`));
  append(wrap, operations);
  if (r.insights.length || r.warnings.length) {
    const insights = el('section', 'panel'); append(insights, sectionTitle('Analysis notes', 'WHAT TO LOOK AT'));
    r.insights.forEach(i => append(insights, append(el('div', `insight insight-${i.severity}`), el('span', 'insight-symbol', i.severity === 'success' ? '✓' : i.severity === 'warning' ? '!' : 'i'), append(el('div'), el('h3', '', i.title), el('p', '', i.detail)))));
    r.warnings.forEach(w => append(insights, append(el('div', 'insight insight-warning'), el('span', 'insight-symbol', '!'), el('p', '', w)))); append(wrap, insights);
  }
  append(wrap, el('p', 'fine-print', 'MACs count multiply-accumulate operations for supported operators with known shapes. Activation storage sums known outputs; it is not peak runtime memory.'));
  return wrap;
}
function renderGraphPage(): HTMLElement {
  const page = el('div', 'page graph-page');
  const heading = sectionTitle('The shape of your model', 'CONNECTED OPERATIONS');
  const controls = el('div', 'graph-controls');
  const redraw = (): void => { const graph = document.getElementById('main-graph'); if (graph) graph.replaceWith(renderGraph(graphWindow)); };
  append(controls, button('Zoom out', () => { zoom = Math.max(.3, zoom - .2); redraw(); }, 'icon-button', 'minus'), button('Fit', () => { zoom = 1; redraw(); }, 'button button-subtle'), button('Zoom in', () => { zoom = Math.min(3, zoom + .2); redraw(); }, 'icon-button', 'plus'));
  append(heading, controls); append(page, heading, renderGraph(graphWindow), append(el('div', 'graph-legend'), badge('Weighted operation', 'mint'), badge('Activation', 'purple'), badge('Transform', 'blue'), el('span', 'muted', 'Select any operation to inspect it.')));
  return page;
}
function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string> = {}): SVGElementTagNameMap[K] {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value)); return node;
}
function renderGraph(limit: number, miniature = false): HTMLElement {
  const r = report!, outer = el('div', `graph-shell ${miniature ? 'miniature' : ''}`); if (!miniature) outer.id = 'main-graph';
  if (!r.nodes.length) return append(outer, el('p', 'empty-inline', 'No execution graph is available in this artifact.'));
  if (r.capabilities.graphAvailable === false || (!r.inputs.length && !r.outputs.length && !r.edges.length)) return append(outer, el('p', 'empty-inline', 'This artifact does not provide an executable forward graph. Explore tensors and architecture metadata in Overview and Layers, or export ONNX to inspect execution and profile inference.'));
  const start = miniature ? 0 : Math.max(0, Math.min(graphStart, Math.max(0, r.nodes.length - limit)));
  const visible = r.nodes.slice(start, start + limit), ids = new Set(visible.map(n => n.id));
  const edges = r.edges.filter(e => ids.has(e.source) && ids.has(e.target));
  const incoming = new Map(visible.map(n => [n.id, 0]));
  const outgoing = new Map<string, string[]>();
  edges.forEach(e => { incoming.set(e.target, (incoming.get(e.target) ?? 0) + 1); outgoing.set(e.source, [...(outgoing.get(e.source) ?? []), e.target]); });
  const levels = new Map<string, number>(), queue = visible.filter(n => incoming.get(n.id) === 0).map(n => n.id);
  queue.forEach(id => levels.set(id, 0));
  for (let i = 0; i < queue.length; i++) for (const next of outgoing.get(queue[i]) ?? []) {
    levels.set(next, Math.max(levels.get(next) ?? 0, (levels.get(queue[i]) ?? 0) + 1)); incoming.set(next, incoming.get(next)! - 1);
    if (incoming.get(next) === 0) queue.push(next);
  }
  // Unresolved cyclic or isolated nodes still remain visible.
  visible.forEach(n => { if (!levels.has(n.id)) levels.set(n.id, 0); });
  const laneCounts = new Map<number, number>(), positions = new Map<string, { x: number; y: number }>();
  visible.forEach(n => { const level = levels.get(n.id)!; const lane = laneCounts.get(level) ?? 0; positions.set(n.id, { x: 40 + level * 236, y: 38 + lane * 106 }); laneCounts.set(level, lane + 1); });
  const width = Math.max(400, 80 + (Math.max(...levels.values()) + 1) * 236 - 36), height = Math.max(190, 76 + Math.max(...laneCounts.values()) * 106 - 28);
  const canvas = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': 'Model operation graph', class: 'model-graph' });
  if (!miniature) { canvas.style.width = `${Math.max(650, width * .72) * zoom}px`; canvas.style.height = `${Math.max(320, height * .72) * zoom}px`; }
  else { canvas.style.width = '100%'; canvas.style.minWidth = visible.length <= 8 ? '100%' : `${Math.min(width * .55, 2400)}px`; }
  const defs = svg('defs'), marker = svg('marker', { id: miniature ? 'arrow-mini' : 'arrow-main', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '6', markerHeight: '6', orient: 'auto-start-reverse' });
  marker.appendChild(svg('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: '#67716d' })); defs.appendChild(marker); canvas.appendChild(defs);
  edges.forEach(edge => {
    const a = positions.get(edge.source)!, b = positions.get(edge.target)!, x1 = a.x + 196, y1 = a.y + 35, x2 = b.x, y2 = b.y + 35;
    canvas.appendChild(svg('path', { d: `M ${x1} ${y1} C ${x1 + 27} ${y1}, ${x2 - 27} ${y2}, ${x2 - 5} ${y2}`, class: `graph-edge ${edge.source === selectedId || edge.target === selectedId ? 'edge-selected' : ''}`, 'marker-end': `url(#${miniature ? 'arrow-mini' : 'arrow-main'})` }));
  });
  visible.forEach(node => {
    const p = positions.get(node.id)!, group = svg('g', { transform: `translate(${p.x},${p.y})`, tabindex: '0', role: 'button', 'aria-label': `${node.name}, ${node.opType}`, 'aria-pressed': String(node.id === selectedId), class: `graph-node ${node.id === selectedId ? 'selected' : ''} op-${opKind(node.opType)}` });
    const title = svg('title'); title.textContent = `${node.name}\n${node.opType}\n${shape(node.outputShapes[0])}`; group.appendChild(title);
    group.appendChild(svg('rect', { width: '196', height: '70', rx: '9', class: 'graph-node-bg' }));
    group.appendChild(svg('rect', { x: '0', y: '17', width: '3', height: '36', rx: '1', class: 'graph-node-accent' }));
    const label = svg('text', { x: '16', y: '26', class: 'graph-node-label' }); label.textContent = node.name.length > 23 ? `${node.name.slice(0, 21)}…` : node.name;
    const sub = svg('text', { x: '16', y: '48', class: 'graph-node-sub' }); sub.textContent = `${node.opType} · ${num(node.parameters)} params`;
    group.append(label, sub); group.addEventListener('click', () => selectNode(node.id)); group.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectNode(node.id); } }); canvas.appendChild(group);
  });
  const scroll = el('div', 'graph-scroll'); scroll.appendChild(canvas); append(outer, scroll);
  if (r.nodes.length > limit) {
    const bar = el('div', 'graph-limit');
    if (miniature) append(bar, el('span', '', `Showing the first ${limit} of ${r.nodes.length.toLocaleString()} operations. Use the Graph tab to page through every operation.`));
    else {
      const page = (to: number): void => { graphStart = Math.max(0, Math.min(to, r.nodes.length - limit)); const graph = document.getElementById('main-graph'); if (graph) graph.replaceWith(renderGraph(limit)); };
      const previous = button('Previous', () => page(start - limit), 'text-button'), next = button('Next', () => page(start + limit), 'text-button');
      previous.disabled = start === 0; next.disabled = start + limit >= r.nodes.length;
      append(bar, el('span', '', `Showing operations ${(start + 1).toLocaleString()}–${Math.min(start + limit, r.nodes.length).toLocaleString()} of ${r.nodes.length.toLocaleString()}. Edges to operations outside this window are hidden.`), previous, next);
    }
    bar.style.display = 'flex'; bar.style.gap = '14px'; bar.style.alignItems = 'center';
    append(outer, bar);
  }
  return outer;
}
function renderLayers(): HTMLElement {
  const page = el('div', 'page'); append(page, sectionTitle('Every operation, in detail', 'LAYER INVENTORY'), el('p', 'section-description', 'Select a row to explore its computation, tensors, and stored weights.'), renderLayerTable()); return page;
}
function renderLayerTable(): HTMLElement {
  const container = el('div', 'table-wrap'); container.id = 'layer-table';
  const table = el('table', 'data-table'), head = el('thead'), row = el('tr');
  ['Operation', 'Output shape', 'Parameters', 'Est. MACs'].forEach(label => append(row, el('th', '', label))); append(head, row); append(table, head);
  const body = el('tbody'), matching = report!.nodes.filter(matches);
  matching.slice(0, 1000).forEach(node => {
    const tr = el('tr', selectedId === node.id ? 'selected-row' : '');
    append(tr, append(el('td'), button(node.name, () => selectNode(node.id), 'table-node'), el('div', 'muted mono table-sub', node.opType)), el('td', 'mono', shape(node.outputShapes[0])), el('td', 'mono numeric', num(node.parameters)), el('td', 'mono numeric', num(node.macs))); append(body, tr);
  });
  append(table, body); append(container, table);
  if (!matching.length) append(container, el('p', 'empty-inline', 'No operations match your search.'));
  if (matching.length > 1000) append(container, el('p', 'fine-print', 'Table limited to 1,000 matching rows. Search to narrow the results.'));
  return container;
}
function renderInspector(): HTMLElement {
  const inspector = el('aside', 'inspector'); inspector.setAttribute('aria-label', 'Operation inspector');
  const node = report!.nodes.find(n => n.id === selectedId);
  if (!node) return append(inspector, append(el('div', 'inspector-empty'), el('span', 'inspector-empty-icon', '⌘'), el('h2', '', 'Look a little closer'), el('p', '', 'Select a layer from the explorer or graph to understand its computation.')));
  append(inspector, append(el('div', 'inspector-heading'), el('div', 'eyebrow', 'OPERATION INSPECTOR'), badge(node.opType, 'mint'), el('h2', '', node.name)));
  const content = el('div', 'inspector-content');
  append(content, el('p', 'explanation', node.explanation.summary));
  if (node.explanation.formula) append(content, el('pre', 'formula', node.explanation.formula));
  if (node.explanation.detail) append(content, el('p', 'muted', node.explanation.detail));
  append(content, append(el('div', 'inspector-metrics'), detailRow('Parameters', num(node.parameters)), detailRow('Weight storage', bytes(node.weightBytes)), detailRow('Est. MACs', num(node.macs)), detailRow('Output storage', bytes(node.activationBytes))));
  for (const [label, names, shapes] of [['Inputs', node.inputs, node.inputShapes], ['Outputs', node.outputs, node.outputShapes]] as const) {
    append(content, el('h3', 'inspector-section-title', label));
    names.forEach((name, i) => append(content, append(el('div', 'inspector-tensor'), el('span', 'mono', name), el('span', 'mono muted', shape(shapes[i])))));
  }
  if (Object.keys(node.attributes).length) append(content, el('h3', 'inspector-section-title', 'Attributes'), el('pre', 'attributes mono', JSON.stringify(node.attributes, null, 2)));
  if (node.weights?.length) {
    append(content, el('h3', 'inspector-section-title', 'Stored weights'));
    node.weights.forEach(w => append(content, append(el('div', 'weight-card'), el('strong', 'mono', w.name), el('div', 'muted mono', `${shape(w.shape)} · ${w.dtype}`), el('div', 'muted', `${num(w.parameters)} elements · ${bytes(w.bytes)}`))));
  }
  if (node.explanation.limitation) append(content, el('p', 'note', node.explanation.limitation));
  append(content, renderNeuron(node)); return append(inspector, content);
}
function renderNeuron(node: ModelNode): HTMLElement {
  const section = el('section', 'neuron-section'); append(section, el('h3', '', 'Inside a neuron'), el('p', 'muted', 'Inspect a supported output unit or weight row. The index is zero-based.'));
  if (!report!.capabilities.neuronInspection || !(node.weights?.length)) return append(section, el('p', 'note', report!.capabilities.reason || 'Neuron weight inspection is unavailable for this operation or format.'));
  const form = el('form', 'neuron-form'), index = el('input', 'number-input'); index.type = 'number'; index.min = '0'; index.step = '1'; index.value = neuron?.nodeId === node.id ? String(neuron.index) : '0'; index.required = true; index.setAttribute('aria-label', 'Neuron index');
  const inspect = button('Inspect unit', () => {}, 'button button-secondary'); inspect.type = 'submit'; inspect.disabled = busy;
  form.addEventListener('submit', e => { e.preventDefault(); const value = Number(index.value); if (Number.isSafeInteger(value) && value >= 0) send({ type: 'neuron', nodeId: node.id, index: value }); }); append(form, index, inspect); append(section, form);
  if (neuron?.nodeId === node.id) {
    const n = neuron; append(section, el('h4', 'neuron-label', n.label), el('pre', 'formula', n.formula), el('p', 'explanation', n.interpretation));
    const heatmap = el('div', 'weight-heatmap'); heatmap.setAttribute('aria-label', 'Sampled neuron weight values');
    const max = Math.max(...n.weights.sample.map(Math.abs), 1e-10);
    n.weights.sample.slice(0, 128).forEach(v => { const cell = el('span', `heat-cell ${v >= 0 ? 'positive' : 'negative'}`); cell.style.opacity = `${.18 + .82 * Math.abs(v) / max}`; cell.title = small(v); append(heatmap, cell); });
    append(section, heatmap, el('p', 'fine-print', `${Math.min(128, n.weights.sample.length)} sampled weights · mint positive / violet negative`), detailRow('Weights', num(n.weights.count)), detailRow('Mean / std', `${small(n.weights.mean)} / ${small(n.weights.std)}`), detailRow('Min / max', `${small(n.weights.min)} / ${small(n.weights.max)}`), detailRow('Nonzero', num(n.weights.nonzero)));
    if (n.bias !== undefined) append(section, detailRow('Bias', small(n.bias)));
    n.notes.forEach(note => append(section, el('p', 'note', note)));
  }
  append(section, el('p', 'fine-print', 'Weights describe a computation. A semantic role needs representative inputs and activation or attribution experiments.'));
  return section;
}
function renderCompute(): HTMLElement {
  const r = report!, hw = r.hardware, page = el('div', 'page compute-page');
  append(page, sectionTitle('Meet the machine', 'COMPUTE & PERFORMANCE'), el('p', 'section-description', 'Available hardware and execution providers describe this environment. Run a benchmark to measure this model.'));
  append(page, append(el('div', 'metrics-grid hardware-metrics'), metric('PROCESSOR', hw.cpu, `${hw.logicalCores} logical cores`), metric('SYSTEM MEMORY', bytes(hw.memoryBytes), 'Physical memory, when detected'), metric('PLATFORM', hw.platform, hw.architecture), metric('RUNTIME PROVIDERS', String(hw.providers.length), 'Reported by ONNX Runtime', true)));
  const devices = el('div', 'device-grid');
  hw.accelerators.forEach(a => append(devices, append(el('div', 'device-card'), append(el('div', 'device-title'), el('span', 'device-icon', '◈'), el('h3', '', a.name), badge(a.available ? 'Detected' : 'Unavailable', a.available ? 'mint' : '')), el('div', 'eyebrow', a.kind), el('p', 'muted', a.detail))));
  if (hw.accelerators.length) append(page, devices);
  if (hw.devices?.length) {
    const inventory = el('section', 'panel'); append(inventory, sectionTitle('GPU inventory', 'READ FROM THE HOST'));
    hw.devices.forEach(device => append(inventory, append(el('div', 'gpu-inventory-row'), append(el('div'), el('h3', '', device.name), el('p', 'muted', `${device.vendor} · ${device.backend} · device ${device.id} · ${device.source}`)), append(el('div', 'gpu-inventory-meta'), el('strong', 'mono', bytes(device.memoryBytes)), el('span', 'muted', device.driver ? `Driver ${device.driver}` : 'Driver not reported')))));
    append(inventory, el('p', 'fine-print', 'Inventory indices can differ from runtime-visible IDs when CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES remap devices.')); append(page, inventory);
  }
  if (hw.backends?.length) {
    const backends = el('section', 'panel'); append(backends, sectionTitle('Execution backends', 'INSTALLED RUNTIME CAPABILITIES'));
    hw.backends.forEach(backend => append(backends, append(el('div', 'backend-row'), append(el('div'), el('h3', '', backend.label), el('p', 'mono muted', backend.provider), el('p', 'muted', backend.detail)), badge(backend.available ? 'Runtime installed' : 'Not installed', backend.available ? 'mint' : ''))));
    append(page, backends);
  }
  const benchmark = el('section', 'panel benchmark-panel');
  append(benchmark, sectionTitle('Measure inference', 'LOCAL BENCHMARK'), el('p', 'muted', 'Uses all-zero synthetic inputs. Latency depends on input shapes, provider, graph optimization, and current system load.'));
  if (!r.capabilities.profiling) append(benchmark, el('p', 'note', r.capabilities.reason || 'Runtime profiling is unavailable for this model format or environment.'));
  const form = el('form', 'profile-form');
  const providerLabel = el('label', 'form-field'), provider = el('select', 'select-input');
  provider.setAttribute('aria-label', 'Execution provider');
  append(providerLabel, el('span', '', 'Execution provider'));
  const native = r.capabilities.profileProviders;
  const choices = native ? native.map(item => item.provider) : hw.providers;
  choices.forEach(p => { const label = native ? native.find(item => item.provider === p)?.label : hw.backends?.find(backend => backend.provider === p)?.label; const option = el('option', '', label ? (native ? label : `${label} (${p})`) : p); option.value = p; append(provider, option); });
  if (!choices.length) append(provider, el('option', '', 'No runtime installed'));
  const preferred = profileDraft?.provider ?? r.profile?.provider ?? choices[0] ?? 'CPUExecutionProvider';
  if (choices.includes(preferred)) provider.value = preferred;
  append(providerLabel, provider);
  const iterationLabel = el('label', 'form-field'), iterations = el('input', 'number-input'); iterations.type = 'number'; iterations.min = '1'; iterations.max = '200'; iterations.step = '1'; iterations.value = profileDraft?.iterations ?? String(r.profile?.iterations ?? 20); iterations.required = true; append(iterationLabel, el('span', '', 'Measured iterations'), iterations);
  append(form, append(el('div', 'profile-options'), providerLabel, iterationLabel));
  const gpuProviders = new Set(['CUDAExecutionProvider', 'ROCMExecutionProvider', 'MIGraphXExecutionProvider', 'TensorrtExecutionProvider']);
  const deviceLabel = el('label', 'form-field'), deviceId = el('input', 'number-input'); deviceId.type = 'number'; deviceId.min = '0'; deviceId.max = '1023'; deviceId.step = '1'; deviceId.required = true; deviceId.value = profileDraft?.deviceId ?? String(r.profile?.deviceId ?? 0);
  append(deviceLabel, el('span', '', 'GPU device ID'), deviceId);
  const fallbackLabel = el('label', 'fallback-field'), allowCpuFallback = el('input'); allowCpuFallback.type = 'checkbox'; allowCpuFallback.checked = profileDraft?.allowCpuFallback ?? r.profile?.allowCpuFallback ?? true;
  append(fallbackLabel, allowCpuFallback, append(el('span'), el('strong', '', 'Allow CPU fallback'), el('small', 'muted', 'Disable to reject operations assigned to CPU.')));
  append(form, append(el('div', 'profile-options'), deviceLabel, fallbackLabel));
  const updateProvider = (): void => { deviceId.disabled = !gpuProviders.has(provider.value); allowCpuFallback.disabled = !gpuProviders.has(provider.value); };
  provider.addEventListener('change', updateProvider); updateProvider();
  const shapesLabel = el('label', 'form-field'), shapes = el('textarea', 'shapes-input mono'); shapes.rows = 4; shapes.spellcheck = false;
  const defaults = Object.fromEntries(r.inputs.map(t => [t.name, t.shape.map(d => typeof d === 'number' && d > 0 ? d : 1)])); shapes.value = profileDraft?.shapes ?? JSON.stringify(r.profile?.inputShapes ?? defaults, null, 2);
  append(shapesLabel, el('span', '', 'Input shapes · JSON'), shapes, el('small', 'muted', 'Dynamic dimensions default to 1. Set the exact shape you want to measure.')); append(form, shapesLabel);
  const run = button('Run benchmark', () => {}, 'button button-primary', 'compute'); run.type = 'submit'; run.disabled = busy || !r.capabilities.profiling || !choices.length;
  form.addEventListener('submit', e => {
    e.preventDefault();
    profileDraft = { provider: provider.value, iterations: iterations.value, deviceId: deviceId.value, allowCpuFallback: allowCpuFallback.checked, shapes: shapes.value };
    try {
      const value: unknown = JSON.parse(shapes.value);
      if (!value || typeof value !== 'object' || Array.isArray(value) || Object.values(value).some(v => !Array.isArray(v) || v.some(d => !Number.isSafeInteger(d) || d <= 0))) throw new Error('Use a JSON object mapping each input name to an array of positive integer dimensions.');
      const n = Number(iterations.value); if (!Number.isInteger(n) || n < 1 || n > 200) throw new Error('Choose between 1 and 200 measured iterations.');
      const gpu = gpuProviders.has(provider.value), device = gpu ? Number(deviceId.value) : 0;
      if (!Number.isInteger(device) || device < 0 || device > 1023) throw new Error('Choose a GPU device ID from 0 to 1023.');
      send({ type: 'profile', provider: provider.value, iterations: n, shapes: value as Record<string, number[]>, deviceId: device, allowCpuFallback: !gpu || allowCpuFallback.checked });
    } catch (e) { error = e instanceof Error ? e.message : 'Invalid input shapes'; render(); }
  });
  append(form, run); append(benchmark, form); append(page, benchmark);
  if (r.profile) {
    const p = r.profile, results = el('section', 'profile-results');
    append(results, append(sectionTitle('Measured performance', 'BENCHMARK RESULTS'), badge(p.provider, 'mint')), append(el('div', 'metrics-grid'), metric('MEDIAN LATENCY', `${small(p.latencyMs.median)} ms`, `${p.iterations} measured runs`, true), metric('P95 LATENCY', `${small(p.latencyMs.p95)} ms`, `${p.warmup} warmup runs excluded`), metric('MEAN LATENCY', `${small(p.latencyMs.mean)} ms`, `${small(p.latencyMs.min)}–${small(p.latencyMs.max)} ms range`), metric('THROUGHPUT', `${num(p.throughput)} /s`, 'Inferences per second')));
    if (p.placement) {
      const placement = el('div', 'panel'); append(placement, sectionTitle('Execution placement', 'VERIFIED FROM THE RUNTIME TRACE'), badge(p.placement.verified ? 'Requested provider observed' : 'Requested provider unverified', p.placement.verified ? 'mint' : ''), detailRow('Device ID', String(p.deviceId ?? 0)), detailRow('Observed providers', p.placement.observedProviders.join(', ') || 'No provider events'), detailRow('CPU fallback', p.placement.cpuFallback ? 'Observed' : 'Not observed'), detailRow('CPU fallback policy', p.allowCpuFallback === false ? 'Disabled' : 'Allowed'));
      append(results, placement);
    }
    if (p.telemetry) {
      const t = p.telemetry, panel = el('div', 'panel');
      append(panel, sectionTitle('Resource use during measured runs', 'SAMPLED TELEMETRY'), badge(`${t.samples} CPU sample${t.samples === 1 ? '' : 's'}`));
      append(panel, detailRow('Analyzer CPU (mean / max)', t.cpuProcessPercent ? `${t.cpuProcessPercent.mean.toFixed(0)}% / ${t.cpuProcessPercent.max.toFixed(0)}% of one core` : 'Unavailable'));
      append(panel, detailRow('Peak process memory', bytes(t.peakRssBytes)));
      if (t.gpu) {
        append(panel, detailRow(`GPU utilization (${t.gpu.source})`, t.gpu.utilizationPercent ? `${t.gpu.utilizationPercent.mean.toFixed(0)}% mean / ${t.gpu.utilizationPercent.max.toFixed(0)}% max · ${t.gpu.samples} samples` : 'Unavailable'));
        append(panel, detailRow('GPU memory in use (max)', t.gpu.memoryUsedBytes ? bytes(t.gpu.memoryUsedBytes.max) : 'Unavailable'));
      }
      t.notes.forEach(note => append(panel, el('p', 'note', note)));
      append(results, panel);
    }
    const tablePanel = el('div', 'panel'); append(tablePanel, sectionTitle('Operator execution', 'RUNTIME TRACE'), el('p', 'muted', 'Provider labels come from runtime trace events. Operator totals include all calls in the trace and may include warmup; they are not end-to-end latency.'));
    const tableWrap = el('div', 'table-wrap'), table = el('table', 'data-table'), head = el('tr'); ['Operation', 'Provider', 'Total time', 'Calls'].forEach(t => append(head, el('th', '', t))); const thead = el('thead'); append(thead, head); append(table, thead);
    const tbody = el('tbody'); p.nodes.slice().sort((a, b) => b.totalMs - a.totalMs).slice(0, 100).forEach(n => append(tbody, append(el('tr'), append(el('td'), el('strong', '', n.name), el('div', 'muted mono table-sub', n.opType)), el('td', 'mono', n.provider), el('td', 'mono numeric', `${small(n.totalMs)} ms`), el('td', 'mono numeric', String(n.calls))))); append(table, tbody); append(tableWrap, table); append(tablePanel, tableWrap);
    if (!p.nodes.length) append(tablePanel, el('p', 'note', 'This provider did not expose operator-level timing in the runtime trace.'));
    if (p.nodes.length > 100) append(tablePanel, el('p', 'fine-print', `Showing the 100 slowest of ${p.nodes.length} traced operations.`));
    p.notes.forEach(note => append(tablePanel, el('p', 'note', note))); append(results, tablePanel); append(page, results);
  }
  if (hw.notes.length) { const notes = el('section', 'panel'); append(notes, sectionTitle('Hardware detection notes')); hw.notes.forEach(note => append(notes, el('p', 'note', note))); append(page, notes); }
  return page;
}
function openRuns(open: boolean): void {
  showRuns = open; persist(); render();
  if (open) requestRuns();
}
function requestRuns(): void { send({ type: 'runs', ids: runIds }); }
function metricText(value: MetricValue | undefined): string {
  if (value === undefined) return '—';
  return typeof value === 'number' ? value.toLocaleString('en', { maximumSignificantDigits: 6 }) : value;
}
const MAX_COMPARED = 6;
function renderRuns(): HTMLElement {
  const page = el('main', 'runs-page');
  append(page, append(sectionTitle('Experiment runs', 'TRACKED ON THIS MACHINE'), button('Refresh', requestRuns, 'button button-subtle')));
  if (!runs) return append(page, el('p', 'muted', 'Reading runs…'));
  append(page, el('p', 'fine-print mono', runs.directory));
  if (!runs.runs.length) {
    append(page, el('p', 'section-description', 'No runs yet. Install the bundled Python package, then log from your training script:'),
      el('pre', 'formula', "import mlmonitor\n\nwith mlmonitor.init(project='demo', config={'lr': 0.001}) as run:\n    for step in range(100):\n        run.log({'loss': 1 / (step + 1)})"),
      button('Install Python package', () => send({ type: 'installPackage' }), 'button button-primary'));
    return page;
  }
  const chosen = new Set(runs.details.map(run => run.id));
  const table = el('table', 'data-table'), head = el('tr'), body = el('tbody');
  ['Compare', 'Run', 'Project', 'Status', 'Started'].forEach(label => append(head, el('th', '', label)));
  runs.runs.forEach(run => {
    const box = el('input'); box.type = 'checkbox'; box.checked = chosen.has(run.id); box.disabled = !box.checked && chosen.size >= MAX_COMPARED; box.setAttribute('aria-label', `Show ${run.name}`);
    box.addEventListener('change', () => { runIds = box.checked ? [...chosen, run.id] : [...chosen].filter(id => id !== run.id); requestRuns(); });
    const series = runs!.details.findIndex(detail => detail.id === run.id);
    append(body, append(el('tr'), append(el('td'), box), append(el('td'), series >= 0 ? el('span', `run-swatch run-color-${series}`) : null, el('span', 'mono', run.name)), el('td', '', run.project), append(el('td'), badge(run.status, run.status === 'finished' ? 'mint' : run.status === 'running' ? 'blue' : 'purple')), el('td', 'mono muted', new Date(run.createdAt * 1000).toLocaleString())));
  });
  const thead = el('thead'); append(thead, head); append(table, thead, body);
  append(page, append(el('div', 'table-wrap runs-list'), table));
  if (runs.total > runs.runs.length) append(page, el('p', 'fine-print', `Showing the newest ${runs.runs.length} of ${runs.total} runs.`));
  if (!runs.details.length) return append(page, el('p', 'muted', `Select up to ${MAX_COMPARED} runs to plot them.`));
  const keys = [...new Set(runs.details.flatMap(run => Object.keys(run.series)))].sort((a, b) => Number(a.startsWith('system/')) - Number(b.startsWith('system/')) || a.localeCompare(b));
  const charts = el('div', 'chart-grid');
  keys.slice(0, 40).forEach(key => append(charts, renderChart(key, runs!.details)));
  append(page, charts);
  if (keys.length > 40) append(page, el('p', 'fine-print', `Showing 40 of ${keys.length} metrics.`));
  for (const [title, field] of [['Config', 'config'], ['Latest values', 'summary']] as const) {
    const names = [...new Set(runs.details.flatMap(run => Object.keys(run[field])))].sort();
    if (!names.length) continue;
    const compare = el('table', 'data-table'), header = el('tr'), rows = el('tbody');
    ['Name', ...runs.details.map(run => run.name)].forEach(label => append(header, el('th', '', label)));
    names.forEach(name => append(rows, append(el('tr'), el('td', 'mono', name), ...runs!.details.map(run => {
      const value = run[field][name];
      return el('td', 'mono', field === 'summary' ? metricText(value as MetricValue | undefined) : value === undefined ? '—' : typeof value === 'string' ? value : JSON.stringify(value));
    }))));
    const top = el('thead'); append(top, header); append(compare, top, rows);
    append(page, append(el('section', 'panel'), sectionTitle(title), append(el('div', 'table-wrap'), compare)));
  }
  return page;
}
function renderChart(key: string, details: RunDetail[]): HTMLElement {
  const card = append(el('section', 'panel chart-card'), el('h3', 'mono', key));
  const lines = details.map(run => (run.series[key] ?? []).filter((point): point is [number, number] => typeof point[1] === 'number'));
  const points = lines.flat();
  const skipped = details.reduce((sum, run) => sum + (run.series[key]?.length ?? 0), 0) - points.length;
  if (points.length) {
    // reduce, not Math.min(...), so long series cannot overflow the argument limit.
    const range = (axis: 0 | 1) => points.reduce(([low, high], p) => [Math.min(low, p[axis]), Math.max(high, p[axis])], [Infinity, -Infinity]);
    const [x0, x1] = range(0), [y0, y1] = range(1);
    const x = (v: number) => x1 === x0 ? 160 : 4 + 312 * (v - x0) / (x1 - x0), y = (v: number) => y1 === y0 ? 60 : 116 - 112 * (v - y0) / (y1 - y0);
    const chart = svg('svg', { viewBox: '0 0 320 120', class: 'run-chart', role: 'img', 'aria-label': `${key} by step, ${metricText(y0)} to ${metricText(y1)}` });
    lines.forEach((line, i) => {
      if (line.length === 1) chart.appendChild(svg('circle', { cx: String(x(line[0][0])), cy: String(y(line[0][1])), r: '3', class: `run-dot run-color-${i}` }));
      else if (line.length) chart.appendChild(svg('polyline', { points: line.map(([s, v]) => `${x(s).toFixed(1)},${y(v).toFixed(1)}`).join(' '), class: `run-line run-color-${i}` }));
    });
    append(card, el('div', 'chart-scale mono muted', `max ${metricText(y1)}`), chart as unknown as HTMLElement, el('div', 'chart-scale mono muted', `min ${metricText(y0)} · steps ${x0}–${x1}`));
  }
  if (skipped) append(card, el('p', 'note', `${skipped} non-finite value${skipped === 1 ? '' : 's'} (NaN or infinity) not plotted.`));
  return card;
}
function renderFooter(): HTMLElement { return append(el('footer', 'footer'), el('span', '', 'MLMonitor'), el('span', '', 'Local analysis · no model upload'), el('span', 'mono', 'schema 1.0')); }
window.addEventListener('message', (event: MessageEvent<HostMessage>) => {
  const message = event.data;
  if (!message || typeof message !== 'object') return;
  if (message.type === 'report') {
    const changed = report?.model.path !== message.report.model.path;
    report = message.report; comparison = message.comparison;
    if (changed) { selectedId = report.nodes[0]?.id ?? ''; neuron = undefined; listLimit = 250; graphStart = 0; zoom = 1; query = ''; profileDraft = undefined; }
    if (!report.nodes.some(n => n.id === selectedId)) selectedId = report.nodes[0]?.id ?? '';
    error = ''; persist(); render();
  } else if (message.type === 'runs') {
    const next: RunsData = { directory: message.directory, total: message.total, runs: message.runs, details: message.details };
    runIds = next.details.map(run => run.id);
    if (JSON.stringify(next) !== JSON.stringify(runs)) { runs = next; if (showRuns) render(); }
  } else if (message.type === 'busy') { busy = message.busy; busyMessage = message.message ?? ''; render(); }
  else if (message.type === 'error') { error = message.message; render(); }
  else if (message.type === 'neuron') { neuron = message.result; render(); }
  else if (message.type === 'navigate') {
    if (message.tab === 'runs') openRuns(true);
    else { tab = message.tab; showRuns = false; persist(); render(); }
  }
});
render();
send({ type: 'ready' });
if (showRuns) requestRuns();
setInterval(() => { if (showRuns && !document.hidden && runs?.runs.some(run => run.status === 'running')) requestRuns(); }, 5000);
