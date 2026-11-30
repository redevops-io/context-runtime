"""What the shared conformance suite does not measure about ``DuckDBGraphProvider``: parity with the reference
provider, physical removal after ``drop``, file modes, bounded recursion on cyclic/dense graphs, the timeout,
concurrency, and injection. Skipped without the optional ``graph`` extra or ``duckdb``."""
from __future__ import annotations

import os
import random
import stat
import threading
import time

import pytest
from graph_require import require

require("runtime_contracts.graph")
require("duckdb")

from runtime_contracts.graph import (DropStatus, InMemoryGraphProvider, RequestError, ScopeNotFound,  # noqa: E402
                                     TruncationReason, UndeclaredRelationType, Vocabulary)
from runtime_contracts.testing import graph_conformance as gc  # noqa: E402
from runtime_contracts.testing.graph_conformance import (FakeClock, commit, complete, edge, node, req,  # noqa: E402
                                                         session)

from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider, sql_templates  # noqa: E402

POSIX = os.name == "posix"
VOCAB = Vocabulary.core().extended(gc.DOMAIN_DOC)
MARKER = "ZXQ-REMNANT-MARKER-7f3a9c"


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def provider(tmp_path, clock):
    p = DuckDBGraphProvider(tmp_path / "graphs", clock=clock.now)
    yield p
    p.close()


def hits_of(result):
    return [(h.node_ref, h.seed, h.depth, h.path) for h in result.hits]


@pytest.mark.parametrize("seed", range(6))
def test_traversal_matches_the_reference_provider(tmp_path, clock, seed):
    rng = random.Random(seed)
    scope = session()
    ref = InMemoryGraphProvider(clock=clock.now, vocabulary=VOCAB)
    db = DuckDBGraphProvider(tmp_path / "g", clock=clock.now, vocabulary=VOCAB)
    try:
        refs = [f"n{i:03d}" for i in range(rng.randint(5, 30))]
        types = ["core.depends_on", "core.calls", "core.supersedes", "x-conformance.related", "core.conflicts_with"]
        edges = [edge(scope, rng.choice(types), rng.choice(refs), rng.choice(refs), locator=f"L{k}",
                      source=f"doc{rng.randint(1, 3)}", valid_from=rng.choice(["", "2026-02-01T00:00:00Z"]),
                      valid_to=rng.choice(["", "2026-09-01T00:00:00Z"])) for k in range(rng.randint(5, 80))]
        cov = complete("doc1", "v1", "core.depends_on", "core.calls")
        for p in (ref, db):
            p.open_scope(scope)
            commit(p, scope, [node(scope, r) for r in refs], edges, cov)
        assert db.snapshot_id(scope) == ref.snapshot_id(scope)
        for _ in range(20):
            r = req(rng.sample(refs + ["ghost"], rng.randint(1, 3)),
                    rng.sample(["core.depends_on", "core.calls", "x-conformance.related", "core.conflicts_with"],
                               rng.randint(1, 3)),
                    direction=rng.choice(["out", "in", "both"]), depth=rng.randint(1, 5), nodes=rng.choice([3, 8, 100]),
                    as_of=rng.choice(["", "2026-05-01T00:00:00Z"]))
            a, b = ref.traverse(scope, r), db.traverse(scope, r)
            assert b.snapshot_id == a.snapshot_id
            if not a.truncated:
                assert hits_of(b) == hits_of(a) and [e.id for e in b.edges] == [e.id for e in a.edges]
                assert b.completeness == a.completeness and b.truncation_reasons == ()
            else:
                assert b.truncated and not b.exact and not b.complete
    finally:
        db.close()


def test_drop_removes_every_file_and_no_marker_survives(provider):
    s, other = session(reg="revoke-me"), session(reg="keep-me")
    provider.open_scope(s)
    provider.open_scope(other)
    commit(provider, s, [node(s, f"{MARKER}-a"), node(s, f"{MARKER}-b")],
           [edge(s, "core.depends_on", f"{MARKER}-a", f"{MARKER}-b", locator=f"loc-{MARKER}", source=f"src-{MARKER}")],
           complete(f"src-{MARKER}", "v1", "core.depends_on"))
    commit(provider, other, [node(other, "x"), node(other, "y")], [edge(other, "core.depends_on", "x", "y")])
    provider.traverse(s, req(f"{MARKER}-a"))

    def scan():
        out = []
        for f in provider.directory.iterdir():
            if not f.name.startswith(provider._prefix(s)):     # only the revoked scope's files (the other scope is still open)
                continue
            try:
                if f.is_file() and MARKER.encode() in f.read_bytes():
                    out.append(f.name)
            except PermissionError:          # Windows: DuckDB holds its files open exclusively while the scope is open
                out.append(f.name + " (locked)")
        return out
    assert scan() and provider.remnants(s), "the marker must be detectable (or the file locked) before the drop (positive control)"
    res = provider.drop(s)
    assert res.status is DropStatus.DROPPED and (res.nodes_removed, res.edges_removed, res.coverage_removed) == (2, 1, 1)
    assert provider.remnants(s) == () and scan() == []
    assert provider.stats(other).edges == 1
    assert provider.drop(s).status is DropStatus.NONE
    with pytest.raises(ScopeNotFound):
        provider.traverse(s, req("a"))


def test_drop_after_a_restart_still_finds_the_files(tmp_path, clock):
    s = session()
    a = DuckDBGraphProvider(tmp_path / "g", clock=clock.now)
    a.open_scope(s)
    commit(a, s, [node(s, f"{MARKER}-1")])
    a.close()
    b = DuckDBGraphProvider(tmp_path / "g", clock=clock.now)
    try:
        assert b.drop(s).status is DropStatus.DROPPED and b.remnants(s) == ()
        assert [f for f in b.directory.iterdir() if MARKER.encode() in f.read_bytes()] == []
    finally:
        b.close()


@pytest.mark.skipif(not POSIX or (POSIX and os.geteuid() == 0), reason="needs a non-root POSIX user")
def test_a_drop_that_cannot_delete_reports_drop_failed(provider):
    s = session()
    provider.open_scope(s)
    commit(provider, s, [node(s, "a")])
    os.chmod(provider.directory, 0o500)
    try:
        res = provider.drop(s)
        assert res.status is DropStatus.DROP_FAILED and res.reason and provider.remnants(s)
    finally:
        os.chmod(provider.directory, 0o700)
    assert provider.drop(s).status is DropStatus.DROPPED and provider.remnants(s) == ()


def test_directory_and_file_modes(tmp_path, clock):
    if not POSIX:
        pytest.skip("POSIX modes")
    p = DuckDBGraphProvider(tmp_path / "private", clock=clock.now)
    try:
        s = session()
        gc.chain(p, s, ["a", "b"])
        assert stat.S_IMODE((tmp_path / "private").stat().st_mode) == 0o700
        files = list((tmp_path / "private").iterdir())
        assert files and all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in files), [f.name for f in files]
    finally:
        p.close()


def test_a_cycle_and_a_dense_graph_are_bounded(provider):
    s = session()
    provider.open_scope(s)
    refs = [f"d{i:02d}" for i in range(50)]
    edges = [edge(s, "core.depends_on", a, b, locator=f"{a}>{b}") for a in refs for b in refs if a != b]
    commit(provider, s, [node(s, r) for r in refs], edges)
    t0 = time.monotonic()
    r = provider.traverse(s, req("d00", depth=8, nodes=1000, timeout=5000))
    assert time.monotonic() - t0 < 5 and len(r.hits) == 50 and r.exact and len(r.edges) == len(edges)
    ring = session(reg="ring")
    gc.chain(provider, ring, [f"r{i}" for i in range(20)] + ["r0"])
    rr = provider.traverse(ring, req("r0", depth=8))
    assert [h.depth for h in rr.hits] == list(range(9)) and TruncationReason.MAX_DEPTH in rr.truncation_reasons


def test_a_real_timeout_interrupts_the_recursion(provider):
    s = session()
    provider.open_scope(s)
    refs = [f"h{i:03d}" for i in range(260)]
    commit(provider, s, [node(s, r) for r in refs],
           [edge(s, "core.depends_on", a, b, locator=f"{a}>{b}") for a in refs for b in refs if a != b][:40_000])
    t0 = time.monotonic()
    r = provider.traverse(s, req("h000", depth=8, nodes=10_000, timeout=1))
    assert time.monotonic() - t0 < 10
    assert r.truncated and not r.complete


def test_concurrent_readers_never_see_a_partial_batch(tmp_path):
    p = DuckDBGraphProvider(tmp_path / "g")
    s = session()
    p.open_scope(s)
    stop, failures, batches = threading.Event(), [], 25

    def writer():
        try:
            for i in range(batches):
                refs = [f"b{i}_{k}" for k in range(6)]
                commit(p, s, [node(s, r) for r in refs],
                       [edge(s, "core.depends_on", a, b, locator=f"{i}:{a}") for a, b in zip(refs, refs[1:])],
                       complete(f"src{i}", "v1", "core.depends_on"))
        except Exception as exc:                                   # pragma: no cover
            failures.append(("writer", exc))
        finally:
            stop.set()

    def reader(k):
        rng = random.Random(k)
        try:
            while not stop.is_set():
                i = rng.randrange(batches)
                r = p.traverse(s, req(f"b{i}_0", depth=5))
                if len(r.hits) not in (0, 6) or (len(r.hits) == 6 and len(r.edges) != 5):
                    failures.append(("torn", i, len(r.hits), len(r.edges)))
        except Exception as exc:
            failures.append((f"reader{k}", exc))

    threads = [threading.Thread(target=writer)] + [threading.Thread(target=reader, args=(k,)) for k in range(3)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not any(t.is_alive() for t in threads) and failures == []
    assert p.stats(s).edges == 5 * batches
    p.close()


HOSTILE = ["x'; DROP TABLE edges; --", 'a" OR 1=1 --', "'); DELETE FROM nodes; --", "a\\'", "]}", "%", "_", "*",
           "ünï-cødé-☃", "${seed}", "$seed", "?", "'||(SELECT value FROM meta)||'", "a" * 500]


def test_hostile_strings_are_only_ever_data(provider):
    s = session()
    provider.open_scope(s)
    refs = [*HOSTILE, "ok"]
    es = ([edge(s, "core.depends_on", "ok", h, locator=h) for h in HOSTILE]
          + [edge(s, "core.depends_on", h, "ok", locator=f"back-{h}") for h in HOSTILE])
    oracle = InMemoryGraphProvider(clock=provider._clock)
    for p in (provider, oracle):
        p.open_scope(s)
        commit(p, s, [node(s, r) for r in refs], es)
    for h in HOSTILE:
        assert hits_of(provider.run_named_query(s, "dependencies_of", {"seed": h})) == \
            hits_of(oracle.run_named_query(s, "dependencies_of", {"seed": h}))
        assert provider.get_node(s, h).ref == h
    st = provider.stats(s)
    assert (st.nodes, st.edges) == (len(refs), 2 * len(HOSTILE))
    for bad in ("core.depends_on') OR 1=1 --", "x-evil.t", "' OR ''='"):
        with pytest.raises(UndeclaredRelationType):
            provider.traverse(s, req("ok", bad))
    with pytest.raises(RequestError):
        provider.run_named_query(s, "dependencies_of", {"seed": "ok", "x": "1"})


def test_every_statement_is_a_constant_with_only_named_parameters():
    import re
    for name, text in sql_templates().items():
        assert set(re.findall(r"\$(\w+)", text)) <= {"seeds", "types", "sym", "cutoff", "as_of", "max_depth", "frontier",
                                                       "visited", "cap", "refs"}, name
        assert all(kw not in text.upper() for kw in ("INSERT", "UPDATE", "DELETE", "DROP", "ATTACH", "COPY")), name
        assert "cypher" not in text.lower() and "gremlin" not in text.lower()
