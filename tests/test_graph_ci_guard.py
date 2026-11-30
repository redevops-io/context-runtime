"""The graph tests must EXECUTE in CI, not skip.

The workflow installs runtime-contracts at a pinned revision and sets ``CR_REQUIRE_GRAPH_TESTS=1``. Under that variable the graph test modules
fail to import instead of skipping, and these checks assert the environment really is what the workflow says it is: the contracts import, the
SQLite and DuckDB providers are usable, and the installed revision is the pinned one. Without the variable (a plain local install) they pass
trivially, so the suite still runs where the extra is not installed.
"""
from __future__ import annotations

import json
import re
from importlib import metadata
from pathlib import Path

import pytest
from graph_require import required

ROOT = Path(__file__).resolve().parents[1]


def _pin() -> str:
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    m = re.search(r"RUNTIME_CONTRACTS_REV:\s*\"?([0-9a-f]{40}|v\d+\.\d+\.\d+)\"?", text)
    assert m, "the workflow must pin RUNTIME_CONTRACTS_REV to a full commit sha or a release tag (never a branch)"
    return m.group(1)


def test_the_workflow_pins_a_full_commit_and_sets_the_require_flag():
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert re.fullmatch(r"[0-9a-f]{40}|v\d+\.\d+\.\d+", _pin())
    pin = re.search(r'graph = \["runtime-contracts @ git\+https://github.com/redevops-io/runtime-contracts.git@([^"]+)"\]',
                    (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pin and pin.group(1) == _pin(), "the `graph` extra and the CI pin must be the same revision"
    assert 'CR_REQUIRE_GRAPH_TESTS: "1"' in text and "graph tests execute" in text.lower()


@pytest.mark.skipif(not required(), reason="only asserted where the workflow requires the graph tests")
def test_the_graph_extra_is_installed_and_usable_in_this_run(tmp_path):
    import duckdb  # noqa: F401
    import runtime_contracts.graph as g
    assert {"memory", "sqlite"} <= set(g.available_providers())
    p = g.open_provider("sqlite", directory=tmp_path / "s")
    p.close()
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    DuckDBGraphProvider(tmp_path / "d").close()


@pytest.mark.skipif(not required(), reason="only asserted where the workflow requires the graph tests")
def test_the_installed_runtime_contracts_is_the_pinned_revision():
    files = [f for f in (metadata.distribution("runtime-contracts").files or []) if f.name == "direct_url.json"]
    assert files, "runtime-contracts was not installed from a VCS URL"
    raw = files[0].locate().read_text(encoding="utf-8")
    info = json.loads(raw)["vcs_info"]
    pin = _pin()
    assert (info["commit_id"] if re.fullmatch(r"[0-9a-f]{40}", pin) else info["requested_revision"]) == pin
