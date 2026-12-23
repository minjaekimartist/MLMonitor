import * as esbuild from 'esbuild';
import { mkdir, copyFile } from 'node:fs/promises';
await mkdir('dist', { recursive: true });
const builds = [
  { entryPoints: ['src/extension.ts'], outfile: 'dist/extension.js', bundle: true, platform: 'node', format: 'cjs', external: ['vscode'], target: 'node20', sourcemap: true },
  { entryPoints: ['webview/main.ts'], outfile: 'dist/webview.js', bundle: true, platform: 'browser', target: 'es2022', sourcemap: true },
];
if (process.argv.includes('--watch')) {
  const contexts = await Promise.all(builds.map(config => esbuild.context(config)));
  await Promise.all(contexts.map(context => context.watch()));
  const { watch } = await import('node:fs');
  await copyFile('webview/styles.css', 'dist/webview.css');
  watch('webview/styles.css', () => copyFile('webview/styles.css', 'dist/webview.css').catch(console.error));
  console.log('Watching extension and webview sources…');
} else {
  await Promise.all(builds.map(config => esbuild.build(config)));
  await copyFile('webview/styles.css', 'dist/webview.css');
}
