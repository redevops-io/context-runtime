# Release 0.7.1

A packaging release on [0.7.0](release-0.7.0.md): agent-harness becomes an optional extra. The full list is in
[CHANGELOG.md](../CHANGELOG.md).

## Why

An application that embeds Context Runtime for contract facts (the agentic-os desktop sidecar) uses only
`context_runtime.contracts` and the source verifier, and neither imports agent-harness. In 0.7.0 agent-harness was still a base
dependency, so the embedding application had to either ship it or carry an unmet requirement that fails `pip check`.

## What changed

- **`agents` extra.** `agent-harness` moves from `dependencies` to the new `agents` extra, at the same commit
  (`1259d1b3`). The `test`, `dev` and `control-plane` extras carry the same pin, so CI and control-plane installs are unchanged.
- **Base install.** `pip install context-runtime` installs pyyaml only. With the `graph` extra, contract-fact extraction,
  linking, resolution (`resolve_context`, `resolve_response`) and `verify_response_against_sources` work without agent-harness.
- **Tool layer.** Without agent-harness, importing `context_runtime.tools` raises `ModuleNotFoundError` naming the `agents`
  extra. The exception's `name` is still `agent_harness`, so a caller that guards the import with `except ImportError` behaves as
  before. Every module built on the tool layer (`integrations.*`, `compression.transcript`, `control_plane`) needs the extra.
- **Container images.** The `Dockerfile` and the demo images already install agent-harness at the pinned commit; only their
  comments change.

## Upgrading from 0.7.0

- If you use the tool layer, the integrations, the transcript compactor or the control plane, install
  `context-runtime[agents]` (or one of `test`, `dev`, `control-plane`).
- If you use only contract facts, `context-runtime[graph]` is enough, and agent-harness is no longer installed.

No runtime behaviour changes.

## Verification

`tests/test_contracts_without_agent_harness.py` imports every `context_runtime.contracts` module, resolves a two-document family
and checks the answer against the stored documents in a fresh interpreter where agent-harness cannot be imported. It runs in
every lane. The new CI job "contracts (no agent-harness)" installs `.[graph]` only, checks that agent-harness is absent and that
`pip check` passes, and runs the same file.
