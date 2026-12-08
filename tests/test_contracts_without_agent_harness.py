"""Contract facts without agent-harness: the install an embedding application ships (0.7.1).

agent-harness is the optional ``agents`` extra. ``context_runtime.contracts`` (extraction, linking, resolution) and the source
verifier must import and work without it, and the tool layer must say which extra it needs. The probe runs in a fresh
interpreter with ``agent_harness`` made unimportable, so this holds in every lane, including lanes that install the extra.

The ``contracts (no agent-harness)`` CI job installs ``.[graph]`` only, runs this file with ``--noconftest`` (the suite's
conftest installs a tool authorizer, which needs the extra) and sets ``CR_REQUIRE_NO_AGENT_HARNESS=1``, so the configuration is
also tested for real, not only simulated.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

if importlib.util.find_spec("runtime_contracts") is None and os.environ.get("CR_REQUIRE_GRAPH_TESTS") != "1" \
        and os.environ.get("CR_REQUIRE_NO_AGENT_HARNESS") != "1":
    pytest.skip("needs the graph extra (runtime-contracts)", allow_module_level=True)

_PROBE = r'''
import importlib, json, pkgutil, sys
sys.modules["agent_harness"] = None                        # unimportable, whether or not it is installed
out = {}

import context_runtime.contracts as C
import context_runtime.compression.contract                # pure text logic, no tool contract
mods = ["context_runtime.contracts", "context_runtime.compression.contract"]
for m in pkgutil.walk_packages(C.__path__, "context_runtime.contracts."):
    importlib.import_module(m.name)
    mods.append(m.name)
out["imported"] = mods

from runtime_contracts.graph import ScopeKind, ScopeRef, compute_snapshot_id
from runtime_contracts.graph import x_contracts as X

A, B = "Alder Systems Ltd", "Brook Logistics Inc"
MSA = (f"MASTER SERVICES AGREEMENT between {A} (\"Supplier\") and {B} (\"Customer\"), made on 2022-01-10.\n\n"
       "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n")
AMENDMENT = "\n\n".join([
    f"AMENDMENT NO. 1 between {A} and {B}, dated 2022-06-01; the changes below apply from the date of signature.",
    "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows.",
    "1. The Monthly Fee is amended to read USD 15,000 in the Agreement."])

scope = ScopeRef("t1", ScopeKind.SESSION_DOCUMENT, "reg-1")
g = C.build("reg-1", [C.Document("msa.txt", MSA), C.Document("a1.txt", AMENDMENT)])
nodes, edges, cov = g.items(scope, recorded_at="2026-12-06T00:00:00Z")
reader = X.ReaderScope((scope,))
snap = C.link_scope(reader, [C.RegistrationFacts.from_graph(g, scope, compute_snapshot_id(scope, edges, cov, nodes))])

def figures(response):
    return [(f["slot"]["key"], f["status"], (f.get("value") or {}).get("raw")) for f in response["context"]["facts"]]

for as_of in ("2022-05-31", "2023-01-01"):
    out[as_of] = figures(C.resolve_response("monthly fee", reader, as_of, snap))
response = C.resolve_response("monthly fee", reader, "2023-01-01", snap)
documents = {sha: text for (_reg, _path), (sha, text) in snap.documents.items()}
out["verified"] = figures(C.source_verifier(documents)(response))
only_base = {sha: text for sha, text in documents.items() if text == MSA}
checked = C.verify_response_against_sources(response, only_base)
out["verified_without_the_amendment"] = None if checked is None else figures(checked)

try:
    import context_runtime.tools                           # noqa: F401
    out["tools"] = "imported"
except ModuleNotFoundError as exc:
    out["tools"] = {"name": exc.name, "message": str(exc)}

out["agent_harness_modules"] = sorted(k for k, v in sys.modules.items() if k.split(".")[0] == "agent_harness" and v is not None)
print(json.dumps(out))
'''


def _probe() -> dict:
    r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=300)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_contract_facts_resolve_and_verify_without_agent_harness():
    out = _probe()
    assert "context_runtime.contracts.source_verify" in out["imported"] and "context_runtime.contracts.context" in out["imported"]
    assert out["2022-05-31"] == [["monthly fee", "in_force", "USD 13,600"]]
    assert out["2023-01-01"] == [["monthly fee", "in_force", "USD 15,000"]]
    assert out["verified"] == out["2023-01-01"]                   # the stored documents bear the answer out
    # without the amendment the figure cannot be re-derived from the stored documents: it is not presented
    assert out["verified_without_the_amendment"] == []
    assert out["agent_harness_modules"] == []


def test_the_tool_layer_names_the_agents_extra_when_agent_harness_is_missing():
    tools = _probe()["tools"]
    assert isinstance(tools, dict), tools
    assert tools["name"] == "agent_harness"                       # callers that guard with `except ImportError` / read .name
    assert "context-runtime[agents]" in tools["message"]


def test_agent_harness_is_an_optional_extra_not_a_base_dependency():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert not [d for d in project["dependencies"] if d.replace(" ", "").startswith("agent-harness")], project["dependencies"]
    extras = project["optional-dependencies"]
    pins = {name: [d for d in deps if d.startswith("agent-harness")] for name, deps in extras.items()}
    assert len(pins["agents"]) == 1 and "@" in pins["agents"][0]
    for name in ("test", "dev", "control-plane"):                # what CI and the control plane install keep the tool layer
        assert pins[name] == pins["agents"], (name, pins[name])
    assert len({p for ps in pins.values() for p in ps}) == 1      # one pin, never two commits


def test_this_lane_really_has_no_agent_harness():
    if os.environ.get("CR_REQUIRE_NO_AGENT_HARNESS") != "1":
        pytest.skip("only the `contracts (no agent-harness)` CI job asserts the real configuration")
    assert importlib.util.find_spec("agent_harness") is None
    import context_runtime.contracts  # noqa: F401
