// Launches a real VS Code with the built extension and runs suite.cjs inside the extension host.
import { runTests } from '@vscode/test-electron';
import { resolve } from 'node:path';
import { mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';

const root = resolve('.');
const workspace = await mkdtemp(resolve(tmpdir(), 'mlmonitor-ws-'));
const python = process.env.MLMONITOR_PYTHON || (process.env.VIRTUAL_ENV ? `${process.env.VIRTUAL_ENV}/bin/python` : 'python3');
try {
  await runTests({
    extensionDevelopmentPath: root,
    extensionTestsPath: resolve(root, 'test/integration/suite.cjs'),
    version: process.env.VSCODE_VERSION || 'stable',
    launchArgs: [workspace, '--disable-extensions', '--disable-workspace-trust', '--user-data-dir', resolve(workspace, '.user')],
    extensionTestsEnv: { MLMONITOR_TEST_PYTHON: python, MLMONITOR_ROOT: root },
  });
} catch (error) {
  console.error('Integration tests failed:', error?.message ?? error);
  process.exit(1);
}
