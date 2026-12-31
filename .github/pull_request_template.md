<!-- Closes #N (one line per issue this PR finishes), or Part of #N. -->

## Contract

<!-- What changes for users: CLI commands, MCP tools, output files, session states; inputs and outputs. -->

## Tests

<!-- Which journey in tests/e2e/ covers it; for a bug, the test that failed before the fix. -->

- [ ] New or changed entry points have an end-to-end journey (or a step in one)
- [ ] Bug fixes start with a test that fails without the fix
- [ ] CI green on macOS, Windows and Linux with no new skips
- [ ] Dependency changes have an upper bound and an updated `uv.lock`
- [ ] README (both languages) updated where needed, `python -m lumora.agent.tool_table` run
