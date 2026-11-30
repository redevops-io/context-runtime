"""``DuckDBGraphProvider`` against the unchanged, shared graph conformance suite (runtime-contracts).

Skipped when the optional ``graph`` extra (runtime_contracts.graph) or ``duckdb`` is not installed; CI skips these
until a runtime-contracts release carries the graph contracts.
"""
from __future__ import annotations

import pytest
from graph_require import require

require("runtime_contracts.graph")
require("duckdb")

from runtime_contracts.graph import GraphProvider  # noqa: E402
from runtime_contracts.testing.graph_conformance import CHECKS, GraphProviderConformance, run_conformance  # noqa: E402

from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider  # noqa: E402


class TestDuckDBProviderConforms(GraphProviderConformance):
    @pytest.fixture(autouse=True)
    def _directory(self, tmp_path):
        self._root, self._n, self._made = tmp_path, 0, []
        yield
        for p in self._made:
            p.close()

    def make_provider(self, *, clock, monotonic, vocabulary):
        self._n += 1       # the suite opens several providers and expects them to be independent
        p = DuckDBGraphProvider(self._root / f"store-{self._n}", clock=clock, monotonic=monotonic,
                                vocabulary=vocabulary)
        self._made.append(p)
        return p


def test_run_conformance_without_pytest_machinery(tmp_path):
    made = []

    def factory(**kw):
        made.append(DuckDBGraphProvider(tmp_path / f"s{len(made)}", **kw))
        return made[-1]
    try:
        report = run_conformance(factory)
    finally:
        for p in made:
            p.close()
    assert report.passed, report.failures
    assert set(report.passed_checks) == set(CHECKS)


def test_satisfies_the_port(tmp_path):
    p = DuckDBGraphProvider(tmp_path / "g")
    try:
        assert isinstance(p, GraphProvider) and p.provider_id == "duckdb"
    finally:
        p.close()
