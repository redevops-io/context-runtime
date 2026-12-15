"""Learned QUALITY per choice — routing on error-character, not just latency/$.

The contextual bandit learns a single scalar reward = quality − λ·cost per (arm, context). That is
enough to pick the cheapest-good-enough arm, but it collapses two very different things into one
number: it cannot say *which* choice is actually better when cost is equal, or better *enough* to
justify more cost — and a genuinely superior provider can be locked out by a noisy scalar reward.

This ledger keeps the two terms apart. Per (context, choice) it tracks a running QUALITY (the
judged / served-relevance signal, with **no** cost penalty) and a running COST, each with a sample
count. Two uses:

  • routing — ``route()`` explores under-sampled choices, then exploits the best *blended* quality
    (quality − w·cost). A higher-quality choice is preferred at equal cost, and a cheap-but-worse
    one is not locked in. The ``choice`` key is arbitrary — a retrieval arm *or* a model/provider —
    so the same ledger routes both axes. This is the concrete answer to "provider-agnostic ≠
    provider-equal": you plug provider keys in and it learns their quality, not just their price.

  • EXPLAIN — ``stats()`` exposes, per candidate, *why* it won (quality X, cost Y, n samples), so
    the planner's choice is inspectable instead of a black-box argmax.

Opt-in and side-effect-free where unused; JSON-persistable; thread-safe (the control plane serves
concurrently). Deterministic ⇒ trivially unit-testable.

The learning kill switch stops it like it stops the bandit: while ``CR_LEARNING_FROZEN=1``, or while this ledger's own
``frozen`` flag is set (a service passes its mode explicitly), ``observe``, ``retract`` and ``forget`` record nothing and
write nothing. Reading (``route``, ``best``, ``stats``) is unaffected.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

from .learning.ledger import is_observed
from .platform_services import atomic_write

DEFAULT_COST_WEIGHT = 0.15   # same trade-off as the reward's COST_LAMBDA, kept comparable


@dataclass(frozen=True)
class QualityStat:
    """A choice's learned quality/cost in one context."""

    choice: str
    n: int
    quality: float   # mean pure-quality signal in [0,1] (no cost penalty)
    cost: float      # mean normalized cost in [0,1]

    def blended(self, cost_weight: float = DEFAULT_COST_WEIGHT) -> float:
        return round(self.quality - cost_weight * self.cost, 6)


#: the ``kind`` of a persisted quality ledger in its learned-state header (learning/state.py)
LEDGER_KIND = "quality-ledger"


class QualityLedger:
    """Per-(context, choice) running quality + cost. ``observe`` after each outcome; ``route`` to
    pick; ``stats`` to explain."""

    def __init__(self, path: str | Path | None = None, cost_weight: float = DEFAULT_COST_WEIGHT, *,
                 scope: dict | None = None, require_approved: bool = False, frozen: bool = False):
        self.path = Path(path) if path else None
        self.frozen = frozen                 # this instance's kill switch; CR_LEARNING_FROZEN=1 stops every instance
        # ctx -> how many times it was forgotten: an observation made before can no longer be retracted (stale)
        self._gen: dict[str, int] = {}
        self.stale_retractions = 0
        # a versioned learned-state file (learning/state.py); anything else at ``path`` is quarantined: not loaded, and
        # never written over
        self.scope = {"learner": "QualityLedger", **(scope or {})}
        self.require_approved = require_approved
        self.quarantined: str | None = None
        self.loaded = False
        self._header: dict | None = None
        self.cost_weight = float(cost_weight)
        # ctx -> choice -> [n, mean_quality, mean_cost]
        self._m: dict[str, dict[str, list[float]]] = {}
        self._lock = threading.Lock()
        self.refused_while_frozen = 0
        if self.path:
            self._load()

    @property
    def is_frozen(self) -> bool:
        from .integrations.bandit import learning_frozen
        return self.frozen or learning_frozen()

    def generation(self, ctx: str) -> int:
        """Changes each time ``ctx`` is forgotten. Pass the value read when observing to ``retract``."""
        with self._lock:
            return self._gen.get(ctx, 0)

    # ── learning ──
    def observe(self, ctx: str, choice: str, quality: float, cost: float) -> None:
        if self.is_frozen:               # the kill switch: nothing is learned, nothing is written
            self.refused_while_frozen += 1
            return
        q = max(0.0, min(1.0, float(quality)))
        c = max(0.0, min(1.0, float(cost)))
        with self._lock:
            row = self._m.setdefault(ctx, {}).setdefault(choice, [0.0, 0.0, 0.0])
            n = row[0] + 1
            row[0] = n
            row[1] += (q - row[1]) / n     # running mean quality
            row[2] += (c - row[2]) / n     # running mean cost
            snapshot = json.dumps(self._m) if self.path else None
        if snapshot is not None:
            self._write(snapshot)

    def retract(self, ctx: str, choice: str, quality: float, cost: float, *, generation: int | None = None) -> bool:
        """Take one observation back out (a revoked outcome, or the old value of a corrected one): the exact inverse of
        ``observe`` with the same arguments. ``generation`` is ``generation(ctx)`` as it was when the observation was
        made: if ``ctx`` was forgotten since, the observation is gone and nothing is taken out (False, counted in
        ``stale_retractions``). Refused (False, counted) while frozen; ``ValueError`` when the choice has no observation
        in ``ctx``."""
        if self.is_frozen:
            self.refused_while_frozen += 1
            return False
        q = max(0.0, min(1.0, float(quality)))
        c = max(0.0, min(1.0, float(cost)))
        with self._lock:
            if generation is not None and generation != self._gen.get(ctx, 0):
                self.stale_retractions += 1
                return False
            row = self._m.get(ctx, {}).get(choice)
            if not row or row[0] < 1:
                raise ValueError(f"no observation of {choice!r} in this context to take back")
            n = row[0] - 1
            if n <= 0:
                del self._m[ctx][choice]
                if not self._m[ctx]:
                    del self._m[ctx]
            else:
                row[0] = n
                row[1] = (row[1] * (n + 1) - q) / n
                row[2] = (row[2] * (n + 1) - c) / n
            snapshot = json.dumps(self._m) if self.path else None
        if snapshot is not None:
            self._write(snapshot)
        return True

    def forget(self, contexts) -> int:
        """Drop every observation in ``contexts`` (retention); their observations can no longer be retracted. Does
        nothing while frozen (retention is suspended then, as in the bandit)."""
        if self.is_frozen:
            return 0
        with self._lock:
            gone = [c for c in contexts if self._m.pop(c, None) is not None]
            for c in contexts:
                self._gen[c] = self._gen.get(c, 0) + 1
            snapshot = json.dumps(self._m) if (self.path and gone) else None
        if snapshot is not None:
            self._write(snapshot)
        return len(gone)

    # ── inspection ──
    def observed(self, ctx: str, choices=None) -> bool:
        """Whether context ``ctx`` holds an observation for one of ``choices`` (keys; default: any): at least one whole
        observation (``learning.ledger.is_observed``), the same rule ``stat``, ``best`` and ``route`` use. Pass the
        choices that may be served now: a row for one that is not is not evidence. Read only; one context's rows are
        read, whatever the size of the ledger."""
        with self._lock:
            rows = self._m.get(ctx, {})
            keys = rows.keys() if choices is None else [c for c in choices if c in rows]
            return any(is_observed(rows[c][0]) for c in keys)

    def stat(self, ctx: str, choice: str) -> QualityStat | None:
        with self._lock:
            row = self._m.get(ctx, {}).get(choice)
            if not row or not is_observed(row[0]):           # the rule observed() uses: one whole observation
                return None
            return QualityStat(choice, int(row[0]), round(row[1], 6), round(row[2], 6))

    def stats(self, ctx: str, choices: list[str] | None = None,
              *, cost_weight: float | None = None) -> list[QualityStat]:
        """Every seen choice in ``ctx`` (or the given ``choices``), sorted by blended quality desc."""
        w = self.cost_weight if cost_weight is None else cost_weight
        keys = choices if choices is not None else list(self._m.get(ctx, {}).keys())
        out = [s for c in keys if (s := self.stat(ctx, c)) is not None]
        out.sort(key=lambda s: -s.blended(w))
        return out

    # ── routing: explore the under-sampled, then exploit the best blended quality ──
    def route(self, ctx: str, choices: list[str], *, min_samples: int = 3,
              cost_weight: float | None = None) -> str | None:
        """Pick a choice: any choice with < ``min_samples`` observations is explored first (the
        least-sampled), otherwise the best blended quality is exploited. Deterministic. Returns
        None only for an empty ``choices`` (so callers can fall back to the bandit on cold start)."""
        if not choices:
            return None
        w = self.cost_weight if cost_weight is None else cost_weight
        counts = {c: (self.stat(ctx, c).n if self.stat(ctx, c) else 0) for c in choices}
        under = [c for c in choices if counts[c] < min_samples]
        if under:
            # least-sampled first; ties broken by input order for determinism
            return min(under, key=lambda c: (counts[c], choices.index(c)))
        return max(choices, key=lambda c: (self.stat(ctx, c).blended(w), -choices.index(c)))

    def best(self, ctx: str, choices: list[str], *, min_samples: int = 1,
             cost_weight: float | None = None) -> str | None:
        """The best blended-quality choice among those with ≥ ``min_samples`` (None if none qualify)."""
        w = self.cost_weight if cost_weight is None else cost_weight
        ranked = [s for s in self.stats(ctx, choices, cost_weight=w) if s.n >= min_samples]
        return ranked[0].choice if ranked else None

    # ── persistence ──
    def _load(self) -> None:
        from .learning import state as learned_state
        try:
            got = learned_state.read(self.path, kind=LEDGER_KIND, scope=self.scope, require_approved=self.require_approved)
        except learned_state.Quarantined as q:
            self.quarantined = q.reason
            return
        if got is None:
            return
        raw, head = got
        try:
            m = {c: {k: [float(x) for x in v] for k, v in rows.items()} for c, rows in raw.items()}
        except Exception as exc:                                     # noqa: BLE001 — a damaged body under a valid header
            self.quarantined = learned_state.quarantine(self.path, f"unreadable: {type(exc).__name__}").reason
            return
        with self._lock:
            self._m = m
        self._header = head
        self.loaded = True

    def _write(self, data: str) -> None:
        from .learning import state as learned_state
        if self.quarantined:              # the file at path is quarantined: it is never written over
            learned_state.warn_not_persisted(self.path, self.quarantined, learner="a quality ledger")
            return
        head = self._header or learned_state.header(LEDGER_KIND, self.scope)
        self._header = {**head, "approval": {"status": learned_state.UNAPPROVED}}   # new learning is not approved
        atomic_write(self.path, learned_state.dumps(self._header, data))

    def to_dict(self) -> dict:
        with self._lock:
            return {c: {k: list(v) for k, v in rows.items()} for c, rows in self._m.items()}
