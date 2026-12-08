"""``DuckDBGraphProvider`` — a graph provider (the ``aos.graph/v1`` port) over one DuckDB file per scope.

The same port, the same contract and the same shared conformance suite as the SQLite provider in
runtime-contracts; a different engine. Where it differs, and why it is here:

* DuckDB is already a Context Runtime store dependency (``context-runtime[duckdb]``), so a server-side
  deployment gets a durable graph without a new package. The contracts are the OPTIONAL ``graph`` extra.
* Traversal is a bounded recursive CTE. DuckDB computes it level by level; the provider bounds it with the
  depth limit, a work cap on rows (an inner ``LIMIT``, which stops the recursion), a timer that calls
  ``interrupt()`` and a per-row check of the injected monotonic clock. Admission (``max_nodes``, token
  budget) happens in Python over rows sorted by (depth, node, via, edge), so a cut result is a prefix of the
  full one in (depth, ref) order, exactly as in the SQLite provider.
* DuckDB cannot open a read-only handle next to a writer in the same process, so reads are separate cursors
  of the one connection and every statement is a module constant with bound parameters only. Relation types are
  validated against the vocabulary before they are bound. There is no Cypher, no Gremlin and no free SQL.
* ``drop(scope)`` closes every cursor and the connection, deletes the database file and its ``.wal`` and
  verifies that nothing of the scope remains (``dropped`` / ``drop_failed`` / ``none``). It is file deletion.
  ``expire`` is a logical delete: DuckDB does not overwrite freed blocks, so physical erasure is ``drop`` only.
* ``Node.value`` (runtime-contracts v0.3.19): the canonical JSON of a node's ``TypedValue`` sits in a
  ``node_values`` table keyed by the node's **id**, which covers the value, as in the SQLite provider. A ref cannot
  change its value (the commit is refused), the snapshot covers values only when some exist, and a store written
  before the table existed gains it on its first valued write and reads as value-free until then.
* Honest limits: one writing process per file (DuckDB's own file lock), no covering indexes (the recursive
  step is a hash join over an adjacency CTE: it scans the edge table once per traversal), files are
  ``chmod 0600`` after each commit (DuckDB creates them with the process umask).

Everything about what ``exact`` and ``complete`` mean is the contract's (see its ``docs/graph-contracts.md``).
"""
from __future__ import annotations

import json
import os
import re
import stat
import threading
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic as _monotonic
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from ..activation import (SQL_ACTIVE, SQL_SET_ACTIVE, SQL_TRAVERSABLE, imported_status, is_active, is_active_status, sql_active,
                          sql_traversable)

try:
    from runtime_contracts.canonical import canonical_json, content_hash
    from runtime_contracts.graph import (MAX_DEPTH_HARD_CAP, MAX_EDGES_HARD_CAP, MAX_NODES_HARD_CAP,
                                         MAX_TIMEOUT_MS_HARD_CAP, ActivationResult, CommitResult, Completeness,
                                         CoverageRecord, CoverageStatus, DeletionResult, DeletionSemantics,
                                         Direction, DropStatus, Edge, EffectiveBounds, EvidenceSpan, ExplainError,
                                         Explanation, ExplainStep, Extractor, GraphContractError, GraphHit,
                                         GraphPack, GraphScope, ImportResult, ItemStatus, NamedQuerySpec, Node,
                                         PackError, Provenance, ProvenanceError, Retention, ScopeError,
                                         ScopeInfo, ScopeNotFound, ScopeRef, ScopeStats, TransactionError,
                                         TraversalRequest, TraversalResult, TruncationReason,
                                         UndeclaredRelationType, UnknownNamedQuery, Vocabulary,
                                         default_named_queries, estimate_node_tokens, parameters_digest)
    from runtime_contracts.graph.models import SNAPSHOT_SCHEMA
    from runtime_contracts.graph.typed_value import TypedValue
except ImportError as exc:                                       # pragma: no cover - exercised without the extra
    from ..graphcontracts import GraphContractsUnavailable
    raise GraphContractsUnavailable(
        "DuckDBGraphProvider needs runtime_contracts.graph (aos.graph/v1): `pip install context-runtime[graph]`"
    ) from exc

STORE_SCHEMA = "aos.graph-duckdb/v1"
_NO_CUTOFF = -(1 << 62)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
#: Rows (edge expansions) one traversal may consume; reaching it is reported as ``max_edges``.
ROW_WORK_CAP = MAX_EDGES_HARD_CAP * MAX_DEPTH_HARD_CAP

Clock = Callable[[], datetime]


def _duckdb():
    try:
        import duckdb
        return duckdb
    except Exception as exc:                                     # noqa: BLE001
        raise RuntimeError("DuckDBGraphProvider needs the optional `duckdb` dependency: "
                           "`pip install context-runtime[duckdb]`") from exc


def parse_ts(value: str) -> datetime:
    """A contract timestamp (``2026-01-31T12:00:00[.ffffff]Z``) as an aware UTC datetime."""
    base, _, frac = value.rstrip("Z").partition(".")
    moment = datetime.strptime(base, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return moment.replace(microsecond=int(frac.ljust(6, "0")[:6])) if frac else moment


def format_ts(moment: datetime) -> str:
    """The contract's spelling of an instant: UTC, ``Z``, trailing fractional zeros dropped."""
    text = moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")
    base, frac = text[:19], text[20:].rstrip("0")
    return f"{base}.{frac}Z" if frac else f"{base}Z"


def req_str(value: Any, name: str, *, max_len: int = 512) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GraphContractError(f"{name} must be a non-empty string")
    if len(value) > max_len:
        raise GraphContractError(f"{name} is longer than {max_len} characters")
    return value


def _us(ts: str) -> int:
    d = parse_ts(ts) - _EPOCH
    return (d.days * 86_400 + d.seconds) * 1_000_000 + d.microseconds


def _dt_us(moment: datetime) -> int:
    d = moment.astimezone(timezone.utc) - _EPOCH
    return (d.days * 86_400 + d.seconds) * 1_000_000 + d.microseconds


class GraphStoreError(RuntimeError):
    """The store cannot be used: not a graph store of this scope, or the directory is unsafe."""


# ---------------------------------------------------------------------------------------------------- SQL
_SCHEMA: Tuple[str, ...] = (
    "CREATE TABLE meta (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)",
    """CREATE TABLE nodes (ref VARCHAR PRIMARY KEY, id VARCHAR NOT NULL, node_type VARCHAR NOT NULL,
        label VARCHAR NOT NULL, recorded_at VARCHAR NOT NULL, recorded_us BIGINT NOT NULL, status VARCHAR NOT NULL)""",
    """CREATE TABLE edges (id VARCHAR PRIMARY KEY, relation_type VARCHAR NOT NULL, src VARCHAR NOT NULL,
        dst VARCHAR NOT NULL, status VARCHAR NOT NULL, imported_from VARCHAR NOT NULL, source_id VARCHAR NOT NULL,
        source_version VARCHAR NOT NULL, content_hash VARCHAR NOT NULL, locator VARCHAR NOT NULL,
        quote_hash VARCHAR NOT NULL, extractor_kind VARCHAR NOT NULL, extractor_id VARCHAR NOT NULL,
        extractor_version VARCHAR NOT NULL, confidence VARCHAR NOT NULL, recorded_at VARCHAR NOT NULL,
        recorded_us BIGINT NOT NULL, valid_from VARCHAR NOT NULL, valid_to VARCHAR NOT NULL,
        valid_from_us BIGINT, valid_to_us BIGINT)""",
    "CREATE INDEX ix_edges_src ON edges (src, relation_type)",
    "CREATE INDEX ix_edges_dst ON edges (dst, relation_type)",
    """CREATE TABLE coverage (source_id VARCHAR NOT NULL, source_version VARCHAR NOT NULL,
        relation_type VARCHAR NOT NULL, status VARCHAR NOT NULL, PRIMARY KEY (source_id, source_version, relation_type))""",
    "CREATE TABLE tombstones (id VARCHAR PRIMARY KEY, kind VARCHAR NOT NULL, deleted_at VARCHAR NOT NULL)",
)
#: ``Node.value``: keyed by node id (an id covers its value), so a value can only attach to the node it was written
#: with. Created with a new store, or on the first valued write to a store made before it existed.
_NODE_VALUES_TABLE = "CREATE TABLE IF NOT EXISTS node_values (id VARCHAR PRIMARY KEY, value_json VARCHAR NOT NULL)"
_HAS_VALUES = "SELECT count(*) FROM information_schema.tables WHERE table_name = 'node_values'"
_VALUES_BY_REF = ("SELECT n.ref, n.id, v.value_json FROM nodes n JOIN node_values v ON v.id = n.id "
                  "WHERE n.ref IN (SELECT unnest($refs))")
_VALUED_NODES = "SELECT n.id, n.status FROM nodes n JOIN node_values v ON v.id = n.id WHERE n.recorded_us > ?"
_ORPHAN_VALUES = "DELETE FROM node_values WHERE id NOT IN (SELECT id FROM nodes)"

_EDGE_COLUMNS = ("id, relation_type, src, dst, status, imported_from, source_id, source_version, content_hash, "
                 "locator, quote_hash, extractor_kind, extractor_id, extractor_version, confidence, recorded_at, "
                 "valid_from, valid_to")
_NODE_COLUMNS = "ref, node_type, label, recorded_at, status"

_ELIGIBLE = (f"{sql_traversable('e')} AND e.relation_type IN (SELECT unnest($types)) AND e.recorded_us > $cutoff "
             "AND ($as_of IS NULL OR ((e.valid_from_us IS NULL OR e.valid_from_us <= $as_of) "
             "AND (e.valid_to_us IS NULL OR $as_of < e.valid_to_us)))")
_LIVE = f"{sql_active('n')} AND n.recorded_us > $cutoff"
_ADJ_TERMS: Mapping[Direction, Tuple[Tuple[str, str, bool], ...]] = {
    Direction.OUT: (("src", "dst", False), ("dst", "src", True)),
    Direction.IN: (("dst", "src", False), ("src", "dst", True)),
    Direction.BOTH: (("src", "dst", False), ("dst", "src", False)),
}


def _adjacency(direction: Direction) -> str:
    """Eligible edges as (a, b, eid) with ``a`` the node the walker stands on. Both endpoints are live nodes."""
    parts = []
    for stand, move, symmetric_only in _ADJ_TERMS[direction]:
        parts.append(
            f"SELECT e.{stand} AS a, e.{move} AS b, e.id AS eid FROM edges e "
            f"JOIN nodes n1 ON n1.ref = e.{stand} AND {sql_active('n1')} AND n1.recorded_us > $cutoff "
            f"JOIN nodes n2 ON n2.ref = e.{move} AND {sql_active('n2')} AND n2.recorded_us > $cutoff "
            f"WHERE {_ELIGIBLE} {'AND e.relation_type IN (SELECT unnest($sym))' if symmetric_only else ''}")
    return " UNION ALL ".join(parts)


def _reach_sql(direction: Direction) -> str:
    """Breadth-first reachability as a recursive CTE. ``UNION`` deduplicates (depth, node, via, edge) rows, so a
    cycle or a dense graph costs at most edges x depth. The inner ``LIMIT`` stops the recursion at the work cap."""
    return (f"WITH RECURSIVE adj AS ({_adjacency(direction)}), reach (depth, node, via, eid) AS ("
            "SELECT 0, n.ref, NULL::VARCHAR, NULL::VARCHAR FROM nodes n "
            f"WHERE n.ref IN (SELECT unnest($seeds)) AND {_LIVE} "
            "UNION SELECT r.depth + 1, adj.b, adj.a, adj.eid FROM reach r JOIN adj ON adj.a = r.node "
            "WHERE r.depth < $max_depth) "
            "SELECT depth, node, via, eid FROM (SELECT depth, node, via, eid FROM reach LIMIT $cap) "
            "ORDER BY depth, node, via, eid")


def _beyond_sql(direction: Direction) -> str:
    return (f"WITH adj AS ({_adjacency(direction)}) SELECT 1 FROM adj WHERE adj.a IN (SELECT unnest($frontier)) "
            "AND adj.b NOT IN (SELECT unnest($visited)) LIMIT 1")


_REACH = {d: _reach_sql(d) for d in Direction}
_BEYOND = {d: _beyond_sql(d) for d in Direction}
_EDGES_AMONG = (f"SELECT {', '.join('e.' + c.strip() for c in _EDGE_COLUMNS.split(','))} FROM edges e "
                "WHERE e.src IN (SELECT unnest($visited)) AND e.dst IN (SELECT unnest($visited)) "
                f"AND {_ELIGIBLE} ORDER BY e.id LIMIT $cap")
_LIVE_SEEDS = (f"SELECT n.ref FROM nodes n WHERE n.ref IN (SELECT unnest($seeds)) AND {_LIVE}")
_NODES_BY_REF = f"SELECT {_NODE_COLUMNS} FROM nodes WHERE ref IN (SELECT unnest($refs))"
_SOURCES = (f"SELECT DISTINCT source_id, source_version FROM edges WHERE {SQL_TRAVERSABLE} AND recorded_us > $cutoff "
            "UNION SELECT source_id, source_version FROM coverage")
_COVERAGE = ("SELECT source_id, source_version, relation_type, status FROM coverage "
             "WHERE relation_type IN (SELECT unnest($types))")
_INSERT_EDGE = ("INSERT INTO edges VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
_INSERT_NODE = "INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?)"


_NAMES = re.compile(r"\$(\w+)")


def _bind(sql: str, pool: Mapping[str, Any]) -> Dict[str, Any]:
    """DuckDB rejects parameters a statement does not use: pick exactly the ones it names."""
    return {n: pool[n] for n in dict.fromkeys(_NAMES.findall(sql))}


def sql_templates() -> Dict[str, str]:
    """Every traversal statement, by name, for audit. Nothing is ever appended to them."""
    out = {f"reach.{d.value}": _REACH[d] for d in Direction}
    out.update({f"beyond_depth.{d.value}": _BEYOND[d] for d in Direction})
    out.update({"edges_among": _EDGES_AMONG, "live_seeds": _LIVE_SEEDS, "nodes_by_ref": _NODES_BY_REF,
                "sources": _SOURCES, "coverage": _COVERAGE})
    return out


def _edge_values(e: Edge) -> Tuple[Any, ...]:
    p = e.provenance
    return (e.id, e.relation_type, e.src, e.dst, e.status.value, e.imported_from, p.source_id, p.source_version,
            p.content_hash, p.evidence_span.locator, p.evidence_span.quote_hash, p.extractor.kind.value,
            p.extractor.id, p.extractor.version, p.confidence, p.recorded_at, _us(p.recorded_at), p.valid_from,
            p.valid_to, _us(p.valid_from) if p.valid_from else None, _us(p.valid_to) if p.valid_to else None)


def _edge_from_row(row: Sequence[Any], scope: ScopeRef) -> Edge:
    (_id, rel, src, dst, status, imported, sid, sver, chash, loc, qh, xk, xid, xver, conf, rec, vf, vt) = row
    prov = Provenance(sid, sver, chash, EvidenceSpan(loc, qh), Extractor(xk, xid, xver), conf, rec, scope, vf, vt)
    return Edge(rel, src, dst, prov, ItemStatus(status), imported)


def _node_from_row(row: Sequence[Any], scope: ScopeRef,
                   values: Optional[Mapping[str, Tuple[str, str]]] = None) -> Node:
    ref, node_type, label, rec, status = row
    stored = values.get(ref) if values else None
    if stored is None:
        return Node(ref, node_type, scope, rec, label, ItemStatus(status))
    node_id, raw = stored
    node = Node(ref, node_type, scope, rec, label, ItemStatus(status), TypedValue.from_dict(json.loads(raw)))
    if node.id != node_id:                                         # a tampered or corrupted value row
        raise GraphStoreError(f"the stored value of node {ref!r} does not match the node's id")
    return node


def _has_values(cur: Any) -> bool:
    return bool(cur.execute(_HAS_VALUES).fetchone()[0])


def _values_of(cur: Any, refs: Iterable[str]) -> Dict[str, Tuple[str, str]]:
    """``ref -> (node id, value JSON)`` for each of ``refs`` that has a value (joined on the node id)."""
    refs = list(refs)
    if not refs or not _has_values(cur):
        return {}
    return {r: (i, v) for r, i, v in cur.execute(_VALUES_BY_REF, {"refs": refs}).fetchall()}


# ---------------------------------------------------------------------------------------------- handles
class _Handle:
    def __init__(self, path: Path, scope: ScopeRef) -> None:
        self.path, self.scope = path, scope
        self.write_lock = threading.RLock()
        self.cv = threading.Condition(threading.Lock())
        self.readers: Set[Any] = set()
        self.conn: Any = None
        self.closed = False
        self.verified = False
        self.retention: Optional[Retention] = None
        self.snapshot_cache: Optional[Tuple[int, str]] = None

    def shutdown(self) -> None:
        with self.cv:
            self.closed = True
            for r in list(self.readers):
                try:
                    r.interrupt()
                except Exception:                                 # noqa: BLE001
                    pass
            deadline = _monotonic() + 10.0
            while self.readers and _monotonic() < deadline:
                self.cv.wait(timeout=0.05)
            stuck = list(self.readers)
        for r in stuck:
            try:
                r.close()
            except Exception:                                     # noqa: BLE001
                pass
        with self.write_lock:
            if self.conn is not None:
                try:
                    self.conn.close()
                except Exception:                                 # noqa: BLE001
                    pass
                self.conn = None


class _Plan:
    def __init__(self) -> None:
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, Edge] = {}
        self.nodes_unchanged = self.edges_unchanged = self.coverage_changed = 0
        self.rejected: List[Tuple[str, str]] = []


class _Transaction:
    def __init__(self, provider: "DuckDBGraphProvider", scope: GraphScope) -> None:
        self._p, self._scope = provider, scope
        self._nodes: List[Node] = []
        self._edges: List[Edge] = []
        self._coverage: List[CoverageRecord] = []
        self._open = True

    def _check(self) -> None:
        if not self._open:
            raise TransactionError("the transaction has ended")

    def upsert_nodes(self, nodes: Iterable[Node]) -> None:
        self._check()
        staged = []
        for n in nodes:
            if not isinstance(n, Node):
                raise GraphContractError("upsert_nodes takes Node values")
            if n.scope != self._scope.ref:
                raise ScopeError("a node belongs to a different scope than the transaction")
            staged.append(n)
        self._nodes.extend(staged)

    def upsert_edges(self, edges: Iterable[Edge]) -> None:
        self._check()
        staged = []
        for e in edges:
            if not isinstance(e, Edge):
                raise ProvenanceError("upsert_edges takes Edge values, and every Edge carries provenance")
            if e.provenance.scope != self._scope.ref:
                raise ScopeError("an edge's provenance names a different scope than the transaction")
            if e.imported_from and is_active(e):
                raise GraphContractError("an imported claim cannot be written active; import it and review it")
            if is_active(e) and e.provenance.extractor.kind.value == "model":
                # N8, as runtime-contracts traversable(): a confirmed relationship is the confirming person's edge
                raise GraphContractError("a model-extracted edge is never active by itself: a person's confirmed "
                                         "relationship is written as the confirming person's edge")
            staged.append(self._p._vocab.normalize_edge(e))
        self._edges.extend(staged)

    def record_coverage(self, records: Iterable[CoverageRecord]) -> None:
        self._check()
        staged = []
        for r in records:
            if not isinstance(r, CoverageRecord):
                raise GraphContractError("record_coverage takes CoverageRecord values")
            staged.append(replace(r, relation_type=self._p._vocab.resolve(r.relation_type).name))
        self._coverage.extend(staged)

    def commit(self) -> CommitResult:
        self._check()
        self._open = False
        nodes, edges, coverage = self._nodes, self._edges, self._coverage
        self._nodes, self._edges, self._coverage = [], [], []
        return self._p._commit(self._scope, nodes, edges, coverage)

    def rollback(self) -> None:
        self._open = False
        self._nodes, self._edges, self._coverage = [], [], []

    def __enter__(self) -> "_Transaction":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Optional[bool]:
        if self._open:
            self.rollback()
        return None


class DuckDBGraphProvider:
    """One DuckDB file per scope under ``directory`` (created ``0700``; files ``chmod 0600`` after each commit)."""

    provider_id = "duckdb"

    def __init__(self, directory: "str | os.PathLike[str]", *, vocabulary: Optional[Vocabulary] = None,
                 clock: Optional[Clock] = None, monotonic: Optional[Callable[[], float]] = None,
                 queries: Optional[Iterable[NamedQuerySpec]] = None) -> None:
        self._duck = _duckdb()
        self._vocab = vocabulary or Vocabulary.core()
        self._clock: Clock = clock or (lambda: datetime.now(timezone.utc))
        self._mono = monotonic or _monotonic
        path = Path(directory).expanduser()
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name == "posix":
            st = path.stat()
            if st.st_uid != os.getuid():
                raise GraphStoreError(f"the graph directory {path} is not owned by this user")
            if stat.S_IMODE(st.st_mode) & 0o077:
                os.chmod(path, 0o700)
        self._dir = path.resolve()
        self._admin = threading.RLock()
        self._handles: Dict[str, _Handle] = {}
        self._queries: Dict[str, NamedQuerySpec] = {}
        for q in (default_named_queries() if queries is None else queries):
            self.register_named_query(q)

    # ------------------------------------------------------------------ vocabulary, queries, files
    @property
    def directory(self) -> Path:
        return self._dir

    def vocabulary(self) -> Vocabulary:
        return self._vocab

    def register_named_query(self, spec: NamedQuerySpec) -> None:
        spec = replace(spec, relation_types=tuple(self._vocab.resolve(t).name for t in spec.relation_types))
        self._queries[spec.name] = spec

    def named_queries(self) -> Tuple[NamedQuerySpec, ...]:
        return tuple(self._queries[k] for k in sorted(self._queries))

    @staticmethod
    def _prefix(scope: "GraphScope | ScopeRef") -> str:
        return "scope-" + scope.key().split(":", 1)[1]

    def _path(self, scope: "GraphScope | ScopeRef") -> Path:
        return self._dir / (self._prefix(scope) + ".graph.duckdb")

    def _secure(self, path: Path) -> None:
        if os.name != "posix":
            return
        for suffix in ("", ".wal"):
            try:
                os.chmod(str(path) + suffix, 0o600)
            except FileNotFoundError:
                pass

    def _open_conn(self, path: Path) -> Any:
        conn = self._duck.connect(str(path))
        conn.execute("SET temp_directory = ''")          # nothing spills to a temp directory
        self._secure(path)
        return conn

    def _init_store(self, path: Path, scope: GraphScope) -> bool:
        existed = path.exists()
        conn = self._open_conn(path)
        try:
            have = conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'meta'").fetchone()[0]
            if not have:
                conn.begin()
                try:
                    for stmt in (*_SCHEMA, _NODE_VALUES_TABLE):
                        conn.execute(stmt)
                    retention = json.dumps(scope.retention.to_dict(), sort_keys=True) if scope.retention else ""
                    conn.executemany("INSERT INTO meta VALUES (?, ?)", [
                        ("schema", STORE_SCHEMA), ("scope", json.dumps(scope.ref.to_dict(), sort_keys=True)),
                        ("retention", retention), ("rev", "0"), ("created_at", format_ts(self._clock()))])
                    conn.commit()
                except BaseException:
                    conn.rollback()
                    raise
            conn.execute("CHECKPOINT")
        finally:
            conn.close()
        self._secure(path)
        return not existed

    def _verify(self, h: _Handle) -> None:
        if h.verified:
            return
        conn = self._conn(h)
        try:
            meta = dict(conn.cursor().execute("SELECT key, value FROM meta").fetchall())
        except self._duck.Error as exc:
            raise ScopeNotFound("the scope is not open on this provider (never opened, or dropped)") from exc
        if meta.get("schema") != STORE_SCHEMA:
            raise GraphStoreError(f"{h.path.name} is not a {STORE_SCHEMA} store")
        if json.loads(meta["scope"]) != h.scope.to_dict():
            raise GraphStoreError("the store belongs to a different scope than its file name says")
        r = meta.get("retention", "")
        h.retention = Retention(**json.loads(r)) if r else None
        h.verified = True

    def _conn(self, h: _Handle) -> Any:
        with h.write_lock:
            if h.closed:
                raise ScopeNotFound("the scope is not open on this provider (never opened, or dropped)")
            if h.conn is None:
                h.conn = self._open_conn(h.path)
            return h.conn

    def _handle(self, scope: GraphScope) -> _Handle:
        path = self._path(scope)
        with self._admin:
            h = self._handles.get(scope.key())
            if h is not None and (h.closed or not path.exists()):
                self._handles.pop(scope.key(), None)
                h.shutdown()
                h = None
            if h is None:
                if not path.exists():
                    raise ScopeNotFound("the scope is not open on this provider (never opened, or dropped)")
                h = _Handle(path, scope.ref)
                self._handles[scope.key()] = h
        self._verify(h)
        return h

    @contextmanager
    def _reading(self, scope: GraphScope) -> Iterator[Tuple[_Handle, Any]]:
        """A cursor inside one read transaction: everything read through it is one snapshot."""
        h = self._handle(scope)
        cur = self._conn(h).cursor()
        with h.cv:
            if h.closed:
                cur.close()
                raise ScopeNotFound("the scope is not open on this provider (never opened, or dropped)")
            h.readers.add(cur)
        try:
            cur.begin()
            yield h, cur
        except self._duck.InterruptException as exc:
            if h.closed:
                raise ScopeNotFound("the scope was dropped while it was being read") from exc
            raise
        finally:
            try:
                cur.rollback()
            except Exception:                                     # noqa: BLE001
                pass
            with h.cv:
                h.readers.discard(cur)
                h.cv.notify_all()
            try:
                cur.close()
            except Exception:                                     # noqa: BLE001
                pass

    @contextmanager
    def _writing(self, scope: GraphScope) -> Iterator[Tuple[_Handle, Any]]:
        h = self._handle(scope)
        with h.write_lock:
            yield h, self._conn(h)

    def close(self) -> None:
        with self._admin:
            handles, self._handles = list(self._handles.values()), {}
        for h in handles:
            h.shutdown()

    def __enter__(self) -> "DuckDBGraphProvider":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _cutoff(self, h: _Handle, now: datetime) -> int:
        r = h.retention
        return _NO_CUTOFF if r is None else _dt_us(now) - r.period_seconds * 1_000_000

    @staticmethod
    def _bump(conn: Any) -> None:
        conn.execute("UPDATE meta SET value = CAST(CAST(value AS BIGINT) + 1 AS VARCHAR) WHERE key = 'rev'")

    # ------------------------------------------------------------------ scopes
    def open_scope(self, scope: GraphScope) -> ScopeInfo:
        path = self._path(scope)
        with self._admin:
            h = self._handles.get(scope.key())
            if h is not None:                                      # release our handle so the file can be probed
                h.shutdown()
                self._handles.pop(scope.key(), None)
            created = self._init_store(path, scope)
            h = _Handle(path, scope.ref)
            self._handles[scope.key()] = h
            self._verify(h)
            if h.retention != scope.retention:
                raise ScopeError("the scope is already open with a different retention")
            return ScopeInfo(scope.ref, created, scope.retention)

    def stats(self, scope: GraphScope) -> ScopeStats:
        try:
            with self._reading(scope) as (h, cur):
                cutoff = self._cutoff(h, self._clock())
                n = cur.execute(f"SELECT COALESCE(SUM(CASE WHEN {SQL_ACTIVE} THEN 1 ELSE 0 END), 0), "
                                f"COALESCE(SUM(CASE WHEN NOT ({SQL_ACTIVE}) THEN 1 ELSE 0 END), 0) "
                                "FROM nodes WHERE recorded_us > ?", [cutoff]).fetchone()
                e = cur.execute(f"SELECT COALESCE(SUM(CASE WHEN {SQL_ACTIVE} THEN 1 ELSE 0 END), 0), "
                                f"COALESCE(SUM(CASE WHEN NOT ({SQL_ACTIVE}) THEN 1 ELSE 0 END), 0) "
                                "FROM edges WHERE recorded_us > ?", [cutoff]).fetchone()
                cov = cur.execute("SELECT count(*) FROM coverage").fetchone()[0]
                tomb = cur.execute("SELECT count(*) FROM tombstones").fetchone()[0]
                return ScopeStats(True, int(n[0]), int(n[1]), int(e[0]), int(e[1]), cov, tomb)
        except ScopeNotFound:
            return ScopeStats(False)

    def drop(self, scope: GraphScope) -> DeletionResult:
        """Revocation: close every cursor and the connection, delete the database and its ``.wal``, verify that
        nothing of the scope remains. ``shared`` is never returned. This is file deletion, not a secure wipe."""
        path, prefix = self._path(scope), self._prefix(scope)
        with self._admin:
            h = self._handles.pop(scope.key(), None)
            nodes = edges = cov = 0
            if h is not None and not h.closed and path.exists():
                try:
                    with h.write_lock:
                        c = self._conn(h).cursor()
                        nodes = c.execute("SELECT count(*) FROM nodes").fetchone()[0]
                        edges = c.execute("SELECT count(*) FROM edges").fetchone()[0]
                        cov = c.execute("SELECT count(*) FROM coverage").fetchone()[0]
                        c.close()
                except Exception:                                 # noqa: BLE001
                    pass
            if h is not None:
                h.shutdown()
            present = [p for p in self._dir.iterdir() if p.name.startswith(prefix)]
            if not present:
                return DeletionResult(scope.ref, DropStatus.NONE)
            if h is None and path.exists():
                try:
                    conn = self._duck.connect(str(path))
                    try:
                        nodes = conn.execute("SELECT count(*) FROM nodes").fetchone()[0]
                        edges = conn.execute("SELECT count(*) FROM edges").fetchone()[0]
                        cov = conn.execute("SELECT count(*) FROM coverage").fetchone()[0]
                    finally:
                        conn.close()
                except Exception:                                 # noqa: BLE001
                    pass
            errors: List[str] = []
            for suffix in (".wal", ".tmp", ""):
                target = Path(str(path) + suffix)
                try:
                    if target.is_dir():
                        import shutil
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    errors.append(f"{target.name}: {exc.strerror or exc}")
            self._fsync_directory()
            remnants = sorted(p.name for p in self._dir.iterdir() if p.name.startswith(prefix))
            if errors or remnants:
                why = "; ".join(errors) if errors else f"files remain after deletion: {', '.join(remnants)}"
                return DeletionResult(scope.ref, DropStatus.DROP_FAILED, nodes, edges, cov, reason=why)
            return DeletionResult(scope.ref, DropStatus.DROPPED, nodes, edges, cov)

    def _fsync_directory(self) -> None:
        if os.name != "posix":
            return
        try:
            fd = os.open(self._dir, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:                                            # pragma: no cover
            pass

    def remnants(self, scope: GraphScope) -> Tuple[str, ...]:
        prefix = self._prefix(scope)
        return tuple(sorted(p.name for p in self._dir.iterdir() if p.name.startswith(prefix)))

    # ------------------------------------------------------------------ retention
    def expire(self, scope: GraphScope) -> DeletionResult:
        """Retention. A logical delete (see the module note): physical erasure is ``drop``."""
        try:
            with self._writing(scope) as (h, conn):
                if h.retention is None:
                    return DeletionResult(scope.ref, DropStatus.NONE)
                now = self._clock()
                cutoff, stamp = self._cutoff(h, now), format_ts(now)
                tombstone = h.retention.deletion is DeletionSemantics.TOMBSTONE
                conn.begin()
                try:
                    dead_nodes = conn.execute("SELECT ref, id FROM nodes WHERE recorded_us <= ?", [cutoff]).fetchall()
                    dead_edges = [r[0] for r in conn.execute(
                        "SELECT id FROM edges WHERE recorded_us <= $c OR src IN (SELECT ref FROM nodes WHERE "
                        "recorded_us <= $c) OR dst IN (SELECT ref FROM nodes WHERE recorded_us <= $c)",
                        {"c": cutoff}).fetchall()]
                    kept = 0
                    if tombstone:
                        rows_t = [(i, "edge", stamp) for i in dead_edges] + [(nid, "node", stamp) for _, nid in dead_nodes]
                        if rows_t:
                            conn.executemany("INSERT OR REPLACE INTO tombstones VALUES (?, ?, ?)", rows_t)
                        kept = len(dead_edges) + len(dead_nodes)
                    if dead_edges:
                        conn.execute("DELETE FROM edges WHERE id IN (SELECT unnest(?))", [dead_edges])
                    if dead_nodes:
                        conn.execute("DELETE FROM nodes WHERE ref IN (SELECT unnest(?))", [[r for r, _ in dead_nodes]])
                        if _has_values(conn):
                            conn.execute("DELETE FROM node_values WHERE id IN (SELECT unnest(?))",
                                         [[i for _, i in dead_nodes]])
                    if dead_nodes or dead_edges:
                        self._bump(conn)
                    conn.commit()
                except BaseException:
                    conn.rollback()
                    raise
                self._secure(h.path)
                status = DropStatus.DROPPED if (dead_nodes or dead_edges) else DropStatus.NONE
                return DeletionResult(scope.ref, status, len(dead_nodes), len(dead_edges), 0, kept)
        except ScopeNotFound:
            return DeletionResult(scope.ref, DropStatus.NONE)

    # ------------------------------------------------------------------ writes
    def begin(self, scope: GraphScope) -> _Transaction:
        self._handle(scope)
        return _Transaction(self, scope)

    def _apply(self, conn: Any, nodes: Sequence[Node], edges: Sequence[Edge],
               coverage: Sequence[CoverageRecord]) -> _Plan:
        plan = _Plan()
        for n in nodes:
            row = conn.execute("SELECT node_type, id FROM nodes WHERE ref = ?", [n.ref]).fetchone()
            if row is None and n.ref in plan.nodes:
                row = (plan.nodes[n.ref].node_type, plan.nodes[n.ref].id)
            if row is None:
                plan.nodes[n.ref] = n
            elif row[0] != n.node_type:
                plan.rejected.append((n.id, f"node {n.ref!r} already exists with type {row[0]!r}"))
            elif row[1] != n.id:
                plan.rejected.append((n.id, f"node {n.ref!r} already exists with a different value"))
            else:
                plan.nodes_unchanged += 1

        def known(ref: str) -> bool:
            return ref in plan.nodes or conn.execute("SELECT 1 FROM nodes WHERE ref = ?", [ref]).fetchone() is not None

        for e in edges:
            eid = e.id
            if eid in plan.edges or conn.execute("SELECT 1 FROM edges WHERE id = ?", [eid]).fetchone():
                plan.edges_unchanged += 1
            elif not known(e.src) or not known(e.dst):
                plan.rejected.append((eid, "an endpoint is not a node of this scope"))
            else:
                plan.edges[eid] = e
        for c in coverage:
            row = conn.execute("SELECT status FROM coverage WHERE source_id = ? AND source_version = ? "
                               "AND relation_type = ?", list(c.key)).fetchone()
            if row is None or row[0] != c.status.value:
                plan.coverage_changed += 1
        return plan

    @staticmethod
    def _persist(conn: Any, plan: _Plan, coverage: Sequence[CoverageRecord]) -> None:
        if plan.nodes:
            conn.executemany(_INSERT_NODE, [(n.ref, n.id, n.node_type, n.label, n.recorded_at, _us(n.recorded_at),
                                             n.status.value) for n in plan.nodes.values()])
        valued = [(n.id, canonical_json(n.value.to_dict())) for n in plan.nodes.values() if n.value is not None]
        if valued or _has_values(conn):
            conn.execute(_NODE_VALUES_TABLE)
            conn.execute(_ORPHAN_VALUES)
            if valued:                     # keyed by node id, which covers the value: a row already there is this value
                conn.executemany("INSERT OR REPLACE INTO node_values VALUES (?, ?)", valued)
        if plan.edges:
            conn.executemany(_INSERT_EDGE, [_edge_values(e) for e in plan.edges.values()])
        for c in coverage:
            conn.execute("DELETE FROM coverage WHERE source_id = ? AND source_version = ? AND relation_type = ?",
                         list(c.key))
            conn.execute("INSERT INTO coverage VALUES (?, ?, ?, ?)", [*c.key, c.status.value])

    def _commit(self, scope: GraphScope, nodes: List[Node], edges: List[Edge],
                coverage: List[CoverageRecord]) -> CommitResult:
        with self._writing(scope) as (h, conn):
            conn.begin()
            try:
                plan = self._apply(conn, nodes, edges, coverage)
                if plan.rejected:
                    raise TransactionError("commit refused, nothing was written: "
                                           + "; ".join(f"{i[:19]}...: {why}" for i, why in plan.rejected))
                self._persist(conn, plan, coverage)
                if plan.nodes or plan.edges or plan.coverage_changed:
                    self._bump(conn)
                snap = self._snapshot(h, conn, self._clock(), cacheable=False)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            self._secure(h.path)
            return CommitResult(len(plan.nodes), plan.nodes_unchanged, len(plan.edges), plan.edges_unchanged,
                                plan.coverage_changed, snap)

    def replace_scope(self, scope: GraphScope, nodes: Sequence[Node], edges: Sequence[Edge],
                      coverage: Sequence[CoverageRecord]) -> CommitResult:
        """Replace the whole content of ``scope`` in **one** transaction: on any failure nothing changes and the previous
        content stays. (Not part of the port; an index rebuild uses it when the provider offers it.) Opens the scope if needed."""
        if not self._path(scope).exists():
            self.open_scope(scope)
        tx = _Transaction(self, scope)
        tx.upsert_nodes(nodes)
        tx.upsert_edges(edges)
        tx.record_coverage(coverage)
        staged_nodes, staged_edges, staged_cov = tx._nodes, tx._edges, tx._coverage
        with self._writing(scope) as (h, conn):
            conn.begin()
            try:
                for table in ("edges", "nodes", "coverage"):   # tombstones (deletion records of expire) are kept
                    conn.execute(f"DELETE FROM {table}")     # constant table names, no input
                if _has_values(conn):
                    conn.execute("DELETE FROM node_values")
                plan = self._apply(conn, staged_nodes, staged_edges, staged_cov)
                if plan.rejected:
                    raise TransactionError("replace refused, nothing was changed: "
                                           + "; ".join(f"{i[:19]}...: {why}" for i, why in plan.rejected))
                self._persist(conn, plan, staged_cov)
                self._bump(conn)
                snap = self._snapshot(h, conn, self._clock(), cacheable=False)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            self._secure(h.path)
            return CommitResult(len(plan.nodes), plan.nodes_unchanged, len(plan.edges), plan.edges_unchanged,
                                plan.coverage_changed, snap)

    def activate(self, scope: GraphScope, ids: Sequence[str], *, reason: str) -> ActivationResult:
        req_str(reason, "reason", max_len=1000)
        with self._writing(scope) as (h, conn):
            conn.begin()
            try:
                done: List[str] = []
                already: List[str] = []
                unknown: List[str] = []
                for i in ids:
                    e = conn.execute("SELECT status, src, dst, extractor_kind FROM edges WHERE id = ?", [i]).fetchone()
                    if e is not None:
                        if is_active_status(e[0]):
                            already.append(i)
                            continue
                        if e[3] == "model":
                            raise GraphContractError("a model-extracted edge is never activated by review alone; a person's "
                                                     "confirmed relationship is written as the confirming person's edge")
                        conn.execute(f"UPDATE edges {SQL_SET_ACTIVE} WHERE id = ?", [i])
                        for ref in (e[1], e[2]):
                            conn.execute(f"UPDATE nodes {SQL_SET_ACTIVE} WHERE ref = ?", [ref])
                        done.append(i)
                        continue
                    n = conn.execute("SELECT status FROM nodes WHERE id = ?", [i]).fetchone()
                    if n is None:
                        unknown.append(i)
                    elif is_active_status(n[0]):
                        already.append(i)
                    else:
                        conn.execute(f"UPDATE nodes {SQL_SET_ACTIVE} WHERE id = ?", [i])
                        done.append(i)
                if done:
                    self._bump(conn)
                snap = self._snapshot(h, conn, self._clock(), cacheable=False)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            self._secure(h.path)
            return ActivationResult(tuple(done), tuple(already), tuple(unknown), snap)

    # ------------------------------------------------------------------ reads
    def get_edge(self, scope: GraphScope, edge_id: str) -> Optional[Edge]:
        with self._reading(scope) as (h, cur):
            cutoff = self._cutoff(h, self._clock())
            row = cur.execute(f"SELECT {_EDGE_COLUMNS} FROM edges WHERE id = ? AND recorded_us > ?",
                              [edge_id, cutoff]).fetchone()
            return None if row is None else _edge_from_row(row, h.scope)

    def get_node(self, scope: GraphScope, ref: str) -> Optional[Node]:
        with self._reading(scope) as (h, cur):
            cutoff = self._cutoff(h, self._clock())
            row = cur.execute(f"SELECT {_NODE_COLUMNS} FROM nodes WHERE ref = ? AND recorded_us > ?",
                              [ref, cutoff]).fetchone()
            return None if row is None else _node_from_row(row, h.scope, _values_of(cur, [ref]))

    def _snapshot(self, h: _Handle, cur: Any, now: datetime, *, cacheable: bool = True) -> str:
        """The contract's ``compute_snapshot_id`` of what ``cur`` sees (cached by revision without retention)."""
        cutoff = self._cutoff(h, now)
        use_cache = cacheable and h.retention is None
        rev = int(cur.execute("SELECT value FROM meta WHERE key = 'rev'").fetchone()[0]) if use_cache else -1
        if use_cache and h.snapshot_cache is not None and h.snapshot_cache[0] == rev:
            return h.snapshot_cache[1]
        edges = sorted([i, s] for i, s in cur.execute("SELECT id, status FROM edges WHERE recorded_us > ?", [cutoff]).fetchall())
        cov = sorted([a, b, c, d] for a, b, c, d in cur.execute(
            "SELECT source_id, source_version, relation_type, status FROM coverage").fetchall())
        values = sorted([i, s] for i, s in cur.execute(_VALUED_NODES, [cutoff]).fetchall()) if _has_values(cur) else []
        snap = content_hash({"schema": SNAPSHOT_SCHEMA, "scope": h.scope.canonical_form(), "edges": edges,
                             "coverage": cov, "values": values or None})
        if use_cache:
            h.snapshot_cache = (rev, snap)
        return snap

    def snapshot_id(self, scope: GraphScope) -> str:
        with self._reading(scope) as (h, cur):
            return self._snapshot(h, cur, self._clock())

    def edge_count(self, scope: GraphScope) -> int:
        """Stored edges of the scope (for cost-model size buckets); not part of the port."""
        with self._reading(scope) as (_h, cur):
            return int(cur.execute("SELECT count(*) FROM edges").fetchone()[0])

    # ------------------------------------------------------------------ traversal
    def traverse(self, scope: GraphScope, request: TraversalRequest) -> TraversalResult:
        with self._reading(scope) as (h, cur):
            return self._traverse(h, cur, request)

    def _traverse(self, h: _Handle, cur: Any, req: TraversalRequest) -> TraversalResult:
        started = self._mono()
        now = self._clock()
        types: Dict[str, Any] = {}
        for t in req.relation_types:
            d = self._vocab.resolve(t)
            types[d.name] = d
        clamped = [n for n, asked, cap in (("max_depth", req.max_depth, MAX_DEPTH_HARD_CAP),
                                           ("max_nodes", req.max_nodes, MAX_NODES_HARD_CAP),
                                           ("timeout_ms", req.timeout_ms, MAX_TIMEOUT_MS_HARD_CAP)) if asked > cap]
        eff = EffectiveBounds(min(req.max_depth, MAX_DEPTH_HARD_CAP), min(req.max_nodes, MAX_NODES_HARD_CAP),
                              min(req.timeout_ms, MAX_TIMEOUT_MS_HARD_CAP))
        deadline = started + eff.timeout_ms / 1000.0
        cutoff = self._cutoff(h, now)
        base: Dict[str, Any] = {"types": sorted(types), "sym": sorted(n for n, d in types.items() if d.symmetric),
                                "cutoff": cutoff, "as_of": _us(req.as_of) if req.as_of else None}
        reasons: Set[TruncationReason] = set()
        scope_ref = h.scope

        live_seeds = {r[0] for r in cur.execute(_LIVE_SEEDS, _bind(_LIVE_SEEDS, {"seeds": list(req.seeds), "cutoff": cutoff})).fetchall()}
        unresolved = [s for s in req.seeds if s not in live_seeds]

        admitted: Dict[str, Tuple[int, str, Tuple[str, ...]]] = {}
        order: List[str] = []
        spent = 0
        timer: Optional[threading.Timer] = None
        fired = {"flag": False}

        def interrupt() -> None:
            fired["flag"] = True
            try:
                cur.interrupt()
            except Exception:                                      # noqa: BLE001
                pass

        if live_seeds:
            timer = threading.Timer(eff.timeout_ms / 1000.0, interrupt)
            timer.daemon = True
            timer.start()
            try:
                sql = _REACH[req.direction]
                rows = cur.execute(sql, _bind(sql, {**base, "seeds": sorted(live_seeds), "max_depth": eff.max_depth,
                                                    "cap": ROW_WORK_CAP + 1})).fetchall()
            except self._duck.InterruptException:
                if not fired["flag"]:
                    raise
                rows = []
                reasons.add(TruncationReason.TIMEOUT)
                cur.rollback()          # DuckDB aborts the transaction on an interrupt; the rest reads a new snapshot
                cur.begin()
            finally:
                timer.cancel()
            if len(rows) > ROW_WORK_CAP:                           # the work cap stopped the recursion mid-level
                reasons.add(TruncationReason.MAX_EDGES)
                last = rows[-1][0]
                rows = [r for r in rows if r[0] < last]            # keep only levels that are complete
            for depth, node, via, eid in rows:
                if self._mono() >= deadline:
                    reasons.add(TruncationReason.TIMEOUT)
                    break
                if node in admitted:
                    continue
                if len(admitted) >= eff.max_nodes:
                    reasons.add(TruncationReason.MAX_NODES)
                    break
                if req.token_budget is not None:
                    cost = self._node_tokens(cur, scope_ref, node)
                    if spent + cost > req.token_budget:
                        reasons.add(TruncationReason.TOKEN_BUDGET)
                        break
                    spent += cost
                if depth == 0:
                    admitted[node] = (0, node, ())
                else:
                    _, seed, path = admitted[via]
                    admitted[node] = (depth, seed, path + (eid,))
                order.append(node)

        edges: List[Edge] = []
        frontier = [r for r in order if admitted[r][0] == eff.max_depth]
        if frontier and TruncationReason.TIMEOUT not in reasons and TruncationReason.MAX_EDGES not in reasons:
            sql = _BEYOND[req.direction]
            if cur.execute(sql, _bind(sql, {**base, "frontier": frontier, "visited": order})).fetchone():
                reasons.add(TruncationReason.MAX_DEPTH)
        if order:
            rows_e = cur.execute(_EDGES_AMONG, _bind(_EDGES_AMONG, {**base, "visited": order,
                                                                    "cap": MAX_EDGES_HARD_CAP + 1})).fetchall()
            if len(rows_e) > MAX_EDGES_HARD_CAP:
                rows_e = rows_e[:MAX_EDGES_HARD_CAP]
                reasons.add(TruncationReason.MAX_EDGES)
            edges = [_edge_from_row(r, scope_ref) for r in rows_e]
        node_rows = {r[0]: r for r in cur.execute(_NODES_BY_REF, _bind(_NODES_BY_REF, {"refs": order})).fetchall()}
        node_values = _values_of(cur, order)
        nodes = tuple(_node_from_row(node_rows[r], scope_ref, node_values) for r in order)
        sources = sorted(cur.execute(_SOURCES, _bind(_SOURCES, {"cutoff": cutoff})).fetchall())
        recorded = {(a, b, c): CoverageStatus(d) for a, b, c, d in cur.execute(_COVERAGE, _bind(_COVERAGE, {"types": base["types"]})).fetchall()}
        coverage = tuple(CoverageRecord(sid, ver, t, recorded.get((sid, ver, t), CoverageStatus.UNKNOWN))
                         for sid, ver in sources for t in sorted(types))
        return TraversalResult(
            scope=scope_ref, snapshot_id=self._snapshot(h, cur, now),
            hits=tuple(GraphHit(r, admitted[r][1], admitted[r][0], admitted[r][2]) for r in order),
            nodes=nodes, edges=tuple(edges), truncation_reasons=tuple(reasons),
            completeness=Completeness(coverage, not reasons, tuple(unresolved)), effective=eff,
            clamped=tuple(clamped))

    @staticmethod
    def _node_tokens(cur: Any, scope: ScopeRef, ref: str) -> int:
        row = cur.execute("SELECT node_type, label, recorded_at FROM nodes WHERE ref = ?", [ref]).fetchone()
        stored = _values_of(cur, [ref]).get(ref)
        value = TypedValue.from_dict(json.loads(stored[1])) if stored is not None else None
        return estimate_node_tokens(Node(ref, row[0], scope, row[2], row[1], value=value))

    def run_named_query(self, scope: GraphScope, name: str, params: Mapping[str, Any]) -> TraversalResult:
        spec = self._queries.get(name) if isinstance(name, str) else None
        if spec is None:
            raise UnknownNamedQuery(f"no named query {name!r}; registered: {sorted(self._queries)}")
        request = spec.bind(params)
        result = self.traverse(scope, request)
        return replace(result, query_name=spec.name, parameters_digest=parameters_digest(spec.validate_params(params)))

    def explain(self, scope: GraphScope, hit: GraphHit) -> Explanation:
        with self._reading(scope) as (h, cur):
            cutoff = self._cutoff(h, self._clock())
            here, steps = hit.seed, []
            for eid in hit.path:
                row = cur.execute(f"SELECT {_EDGE_COLUMNS} FROM edges WHERE id = ? AND recorded_us > ? "
                                  f"AND {SQL_TRAVERSABLE}", [eid, cutoff]).fetchone()
                if row is None:
                    raise ExplainError(f"edge {eid} is no longer in the graph")
                e = _edge_from_row(row, h.scope)
                if e.id != eid or e.src != here and e.dst != here:
                    raise ExplainError("the edge chain is not connected")
                nxt = e.dst if e.src == here else e.src
                steps.append(ExplainStep(e, here, nxt))
                here = nxt
            if here != hit.node_ref:
                raise ExplainError("the edge chain does not end at the hit")
            return Explanation(hit, tuple(steps))

    # ------------------------------------------------------------------ portability
    def export_pack(self, scope: GraphScope) -> GraphPack:
        with self._reading(scope) as (h, cur):
            now = self._clock()
            cutoff = self._cutoff(h, now)
            rows = cur.execute(f"SELECT {_NODE_COLUMNS} FROM nodes WHERE {SQL_ACTIVE} AND recorded_us > ?",
                               [cutoff]).fetchall()
            node_values = _values_of(cur, [r[0] for r in rows])
            nodes = tuple(_node_from_row(r, h.scope, node_values) for r in rows)
            edges = tuple(_edge_from_row(r, h.scope) for r in cur.execute(
                f"SELECT {_EDGE_COLUMNS} FROM edges WHERE {SQL_TRAVERSABLE} AND recorded_us > ?", [cutoff]).fetchall())
            return GraphPack.build(scope.ref, nodes, edges, snapshot_id=self._snapshot(h, cur, now))

    def import_pack(self, scope: GraphScope, pack: GraphPack) -> ImportResult:
        p_nodes, p_edges = pack.verify()
        if pack.scope.kind is not scope.kind:
            raise PackError("a pack of one scope kind cannot be imported into another")
        with self._writing(scope) as (h, conn):
            stamp = format_ts(self._clock())
            nodes = [Node(n.ref, n.node_type, scope.ref, stamp, n.label, imported_status(), n.value)
                     for n in p_nodes]
            edges: List[Edge] = []
            rejected: List[Tuple[str, str]] = []
            for e in p_edges:
                try:
                    prov = replace(e.provenance, scope=scope.ref, recorded_at=stamp)
                    edges.append(self._vocab.normalize_edge(
                        Edge(e.relation_type, e.src, e.dst, prov, imported_status(), pack.digest)))
                except UndeclaredRelationType as exc:
                    rejected.append((e.id, str(exc)))
            conn.begin()
            try:
                plan = self._apply(conn, nodes, edges, ())
                self._persist(conn, plan, ())
                if plan.nodes or plan.edges:
                    self._bump(conn)
                snap = self._snapshot(h, conn, self._clock(), cacheable=False)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            self._secure(h.path)
            bad = dict(plan.rejected)
            return ImportResult(pack.digest, len(plan.nodes), len(plan.edges),
                                plan.nodes_unchanged + plan.edges_unchanged, tuple(rejected + plan.rejected), snap,
                                tuple(sorted(n.id for n in nodes)),
                                tuple(sorted(e.id for e in edges if e.id not in bad)))
