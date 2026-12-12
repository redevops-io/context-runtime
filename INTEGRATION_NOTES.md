# Integration notes: integration/all-2026-12-12 (context-runtime)

Built 2026-12-12 from `feat/provider-policy` (7a583b4), merging `feat/governed-mcp-bridge` (d3b63ac). Local only: nothing pushed, no PR.

## Merge order and conflicts

1. Base: `feat/provider-policy`.
2. `feat/governed-mcp-bridge` (d3b63ac). That branch is main at 1207526 (0.7.2) plus one commit (the typed MCP client); it does not contain the policy engine.
   Conflicts: **`CHANGELOG.md` only** (both branches add an entry under `## Unreleased / ### Added`). Resolution: keep both entries, policy first.
   `context_runtime/tools/mcp.py` and `tests/test_mcp_discovery_and_failures.py` merged without conflict (the policy branch does not touch them).

## Shared core file

`context_runtime/policy/data_use.py` is the engine file kept byte-identical with agentic-os
(`agentic_os/integrations/business/data_use.py`). It is unchanged by the MCP bridge merge.
sha256 `c1208edaa9c4f3e7c2fc48044970c87e8c872a0ed2ccf3fa5b838be905864fcb` in both integration worktrees (verified with `cmp`);
`tests/test_data_use_policy.py` pins the same value and passes.

## Things the two branches define separately (not conflicts)

- The MCP tool fingerprint algorithm exists twice on purpose: `MCPToolDescriptor.fingerprint()` here and `agentic_os/governed_mcp/pins.py::schema_hash`
  in agentic-os (the latter does not import the former so it does not depend on the installed client version). They must stay in agreement; an agentic-os test asserts it when this package is installed.

## Verification

Full `tests/` run with the agentic-os test venv (no numpy, pandas, cupy or intelligence_gateway installed, so those tests skip): 3,695 passed, 72 skipped, 8 failed.
The 8 failures are all in `tests/test_analytical_retriever.py` and are identical on a clean `origin/main` (1207526) worktree (3,624 passed, 72 skipped, 8 failed): pre-existing, environment-related, not caused by this merge.
The +71 passing tests are the policy and MCP-client tests. The agentic-os governed-MCP suite (117 passed, 3 skipped) was run against this worktree installed editable.
