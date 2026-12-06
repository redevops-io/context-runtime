"""``Node.value`` in ``DuckDBGraphProvider`` beyond the shared ``node_values`` conformance check: parity of values and
snapshot ids with the reference provider, a store written before the ``node_values`` table existed, a tampered value
row, retention and drop. Skipped without the optional ``graph`` extra or ``duckdb``."""
from __future__ import annotations

import json
import random

import pytest
from graph_require import require

require("runtime_contracts.graph")
require("duckdb")

from runtime_contracts.graph import DropStatus, InMemoryGraphProvider, Node, TransactionError  # noqa: E402
from runtime_contracts.graph.typed_value import TypedValue  # noqa: E402
from runtime_contracts.testing.graph_conformance import (T0, FakeClock, commit, edge, memory, node,  # noqa: E402
                                                         req, session)

from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider, GraphStoreError  # noqa: E402

FEE = TypedValue.money("13600", "USD", raw="USD 13,600")


@pytest.fixture
def clock():
    return FakeClock()


def valued(scope, ref, value, at=T0):
    return Node(ref, "x-contracts.assertion", scope.ref, at, ref, value=value)


def _values(rng):
    return rng.choice([None, FEE, TypedValue.duration(rng.randint(1, 90), "day", raw="n days"),
                       TypedValue.count(rng.randint(0, 9), raw="n"), TypedValue.none(raw="no fee")])


@pytest.mark.parametrize("seed", range(4))
def test_values_and_snapshots_match_the_reference_provider(tmp_path, clock, seed):
    rng = random.Random(seed)
    s = session(reg=f"v{seed}")
    ref = InMemoryGraphProvider(clock=clock.now)
    db = DuckDBGraphProvider(tmp_path / "g", clock=clock.now)
    try:
        refs = [f"n{i:02d}" for i in range(rng.randint(3, 15))]
        nodes = [Node(r, "entity", s.ref, T0, r, value=_values(rng)) for r in refs]
        edges = [edge(s, "core.depends_on", rng.choice(refs), rng.choice(refs), locator=f"L{k}") for k in range(8)]
        for p in (ref, db):
            p.open_scope(s)
            commit(p, s, nodes, edges)
        assert db.snapshot_id(s) == ref.snapshot_id(s)
        for r in refs:
            assert db.get_node(s, r) == ref.get_node(s, r)
        a, b = ref.traverse(s, req(refs[0], depth=4)), db.traverse(s, req(refs[0], depth=4))
        assert b.nodes == a.nodes and b.snapshot_id == a.snapshot_id
        assert db.export_pack(s).digest == ref.export_pack(s).digest
    finally:
        db.close()


def test_a_store_without_the_values_table_opens_and_gains_it_on_a_valued_write(tmp_path, clock):
    s = session(reg="legacy")
    p = DuckDBGraphProvider(tmp_path / "g", clock=clock.now)
    try:
        p.open_scope(s)
        commit(p, s, [node(s, "plain")])
        plain = p.snapshot_id(s)
        with p._writing(s) as (_h, conn):            # what a store written before node_values existed looks like
            conn.execute("DROP TABLE node_values")
        p.close()
        q = DuckDBGraphProvider(tmp_path / "g", clock=clock.now)
        try:
            assert q.get_node(s, "plain").value is None and q.snapshot_id(s) == plain
            commit(q, s, [valued(s, "a1", FEE)])
            assert q.get_node(s, "a1").value == FEE and q.snapshot_id(s) != plain
        finally:
            q.close()
    finally:
        p.close()


def test_a_tampered_value_row_is_refused_on_read(tmp_path, clock):
    s = session(reg="tamper")
    p = DuckDBGraphProvider(tmp_path / "g", clock=clock.now)
    try:
        p.open_scope(s)
        commit(p, s, [valued(s, "a1", FEE)])
        other = TypedValue.money("5600", "USD", raw="USD 5,600")
        with p._writing(s) as (_h, conn):
            conn.execute("UPDATE node_values SET value_json = ?", [json.dumps(other.to_dict())])
        with pytest.raises(GraphStoreError):
            p.get_node(s, "a1")
    finally:
        p.close()


def test_a_value_cannot_change_in_one_batch_either(tmp_path, clock):
    s = session(reg="batch")
    p = DuckDBGraphProvider(tmp_path / "g", clock=clock.now)
    try:
        p.open_scope(s)
        with pytest.raises(TransactionError):
            commit(p, s, [valued(s, "a1", FEE), valued(s, "a1", TypedValue.none(raw="nil"))])
        assert p.get_node(s, "a1") is None
    finally:
        p.close()


def test_expire_and_drop_remove_values(tmp_path, clock):
    s = session(reg="ret")
    mem = memory(days=1)
    p = DuckDBGraphProvider(tmp_path / "g", clock=clock.now)
    try:
        p.open_scope(mem)
        commit(p, mem, [valued(mem, "old", FEE)])
        clock.advance(2 * 86_400)
        assert p.expire(mem).nodes_removed == 1
        with p._reading(mem) as (_h, cur):
            assert cur.execute("SELECT count(*) FROM node_values").fetchone()[0] == 0
        p.open_scope(s)
        commit(p, s, [valued(s, "a1", FEE)])
        assert p.drop(s).status is DropStatus.DROPPED and p.remnants(s) == ()
    finally:
        p.close()
