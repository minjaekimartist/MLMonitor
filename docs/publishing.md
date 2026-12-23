# Publishing

The package script builds a `.vsix` that anyone can install with `code --install-extension`. Marketplace publication needs
accounts only the project owner can create, so it is not automated beyond an optional step.

1. **Publisher.** `package.json` uses the placeholder publisher `mlmonitor`. Create a publisher at
   <https://marketplace.visualstudio.com/manage>, then set `"publisher"` to its ID. IDs are global; `mlmonitor` may be taken.
2. **Token.** Create an Azure DevOps personal access token with the *Marketplace → Manage* scope and add it to the
   repository as the `VSCE_PAT` secret. Without the secret, the release workflow still builds and attaches the `.vsix`.
3. **Release.** Update `CHANGELOG.md`, bump `version` in `package.json` (and `analyzer/pyproject.toml`), merge, then
   `git tag v<version> && git push origin v<version>`. The workflow refuses a tag that does not match `package.json`.
4. **Analyzer packaging.** The extension runs the bundled `analyzer/` with the user's own Python, so no wheel needs to
   be published. Optional ML packages stay the user's choice (see the README).

Before the first Marketplace listing, check the README's claims against what you have tested: CUDA/ROCm on real hardware
(`python -m mlmonitor doctor`) and Windows are not covered by the project's tests.
