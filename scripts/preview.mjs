/** Development preview of the exact webview bundle; not shipped in the extension. */
import http from 'node:http';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { resolve, join, delimiter } from 'node:path';

const port = Number(process.env.PORT || 4173);
const python = process.env.MLMONITOR_PYTHON || 'python3';
const root = resolve('.');
// Opt-in: serve one fixed model through the real analyzer instead of the demo. The browser cannot choose the path.
const model = process.env.MLMONITOR_PREVIEW_MODEL ? resolve(process.env.MLMONITOR_PREVIEW_MODEL) : undefined;
function analyze(args) {
  return new Promise((resolveResult, reject) => {
    const child = spawn(python, ['-m', 'mlmonitor', ...args], { env: { ...process.env, PYTHONPATH: [join(root, 'analyzer'), process.env.PYTHONPATH].filter(Boolean).join(delimiter) } });
    let out = '', err = '';
    child.stdout.on('data', chunk => out += chunk);
    child.stderr.on('data', chunk => err += chunk);
    child.on('error', reject);
    child.on('close', code => { try { const data = JSON.parse(out); code ? reject(new Error(data.error || err)) : resolveResult(data); } catch (error) { reject(error); } });
  });
}
const routes = { '/webview.js': ['dist/webview.js', 'text/javascript'], '/webview.css': ['dist/webview.css', 'text/css'] };
const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'self'; style-src 'self'; script-src 'self'; img-src data:;"><title>MLMonitor Preview</title><link rel="stylesheet" href="/webview.css"></head><body><div id="app"></div><script src="/bridge.js"></script><script src="/webview.js"></script></body></html>`;
const bridge = `let saved; window.acquireVsCodeApi=()=>({getState:()=>saved,setState:s=>saved=s,postMessage:async message=>{if(message.type==='ready')return;try{window.postMessage({type:'busy',busy:true,message:'Analyzing locally…'},'*');const response=await fetch('/api',{method:'POST',body:JSON.stringify(message)});const data=await response.json();window.postMessage(data,'*')}catch(error){window.postMessage({type:'error',message:String(error)},'*')}finally{window.postMessage({type:'busy',busy:false},'*')}}});`;
const server = http.createServer(async (req, res) => {
  try {
    if (req.url === '/') { res.setHeader('Content-Type', 'text/html'); res.end(html); return; }
    if (req.url === '/bridge.js') { res.setHeader('Content-Type', 'text/javascript'); res.end(bridge); return; }
    if (routes[req.url]) { const [file, type] = routes[req.url]; res.setHeader('Content-Type', type); res.end(await readFile(join(root, file))); return; }
    if (req.url === '/api' && req.method === 'POST') {
      let body = ''; for await (const chunk of req) { body += chunk; if (body.length > 10000) throw new Error('Message too large'); }
      const message = JSON.parse(body);
      let data;
      if (model && (message.type === 'demo' || message.type === 'open')) data = { type: 'report', report: await analyze(['analyze', model]) };
      else if (model && message.type === 'neuron') data = { type: 'neuron', result: await analyze(['neuron', model, '--node', String(message.nodeId), '--index', String(Number(message.index))]) };
      else if (model && message.type === 'profile') {
        const shapes = JSON.stringify(message.shapes ?? {});
        const args = ['profile', model, '--provider', String(message.provider), '--iterations', String(Number(message.iterations)), '--shapes', shapes, '--device-id', String(Number(message.deviceId ?? 0)), ...(message.allowCpuFallback === false ? ['--no-cpu-fallback'] : [])];
        const report = await analyze(['analyze', model]);
        report.profile = await analyze(args);
        data = { type: 'report', report };
      }
      else if (message.type === 'demo' || message.type === 'open') data = { type: 'report', report: await analyze(['demo']) };
      else if (message.type === 'runs') {
        const list = await analyze(['runs', 'list']);
        const ids = Array.isArray(message.ids) ? message.ids.map(String) : list.runs.slice(0, 1).map(run => run.id);
        data = { type: 'runs', ...list, details: ids.length ? (await analyze(['runs', 'show', ...ids])).runs : [] };
      }
      else if (message.type === 'compare') data = { type: 'report', report: await analyze(['demo']), comparison: await analyze(['analyze', join(root, 'examples/generated/tiny-branch.onnx')]) };
      else if (message.type === 'neuron') data = { type: 'neuron', result: await analyze(['neuron', 'demo', '--node', message.nodeId, '--index', String(message.index)]) };
      else if (message.type === 'profile') data = { type: 'error', message: 'Use the installed extension or CLI to profile a model file.' };
      else if (message.type === 'export') { await mkdir('artifacts', { recursive: true }); await writeFile('artifacts/demo.mlmonitor.json', JSON.stringify(await analyze(['demo']), null, 2)); data = { type: 'busy', busy: false }; }
      else data = { type: 'busy', busy: false };
      res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(data)); return;
    }
    res.statusCode = 404; res.end('Not found');
  } catch (error) { res.statusCode = 500; res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify({ type: 'error', message: error.message })); }
});
server.listen(port, '127.0.0.1', () => console.log(`MLMonitor preview: http://127.0.0.1:${port}`));
