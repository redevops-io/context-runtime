"""The shared learning core for Context Runtime app integrations (the fleet pattern).

Every tenant (sidekick, redevops-rag, …) makes a discrete choice keyed by intent
bucket and gets a measurable reward back. That is a contextual bandit. This module is
that bandit, generic over any *arm* object exposing a ``.key: str``. App-specific
arms and reward functions live in each tenant's module; the learning is shared here.

This is the v0.1-achievable stand-in for the v0.3 River contextual bandit — same
select/update/reward seam, so swapping in River later is a drop-in.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
from typing import NamedTuple, Protocol

_log = logging.getLogger("context_runtime.learning")

# Whether the work running in this context may change learned state. A service sets it per request from the caller's
# credential (the control plane: only a credential authorized to learn may; a read-only tenant key may not), and a queued
# learning job carries the value of the request that caused it. Outside any request (a library user, a script, a test
# that builds a tenant directly) nothing sets it and learning is governed by the kill switch alone.
_REQUEST_MAY_LEARN: contextvars.ContextVar[bool] = contextvars.ContextVar("context_runtime_request_may_learn", default=True)


def request_may_learn() -> bool:
    """False while running for a caller that is not authorized to change learned state."""
    return _REQUEST_MAY_LEARN.get()


@contextlib.contextmanager
def request_learning(allowed: bool):
    """Run the enclosed work as a caller that may (``True``) or may not (``False``) change learned state."""
    token = _REQUEST_MAY_LEARN.set(bool(allowed))
    try:
        yield
    finally:
        _REQUEST_MAY_LEARN.reset(token)


def learning_frozen() -> bool:
    """True when nothing may be learned here: the process-wide kill switch is on (``CR_LEARNING_FROZEN=1``), or the work
    runs for a caller that is not authorized to change learned state (``request_learning(False)``). Every learner that
    honours the switch reads it here, so they all agree on what "frozen" means.

    For the library this is permissive on purpose: ``CR_LEARNING_FROZEN`` unset, or set to anything but ``1``/``true``/
    ``yes``/``on``, means learning is on, so code that embeds a learner keeps learning as it always has. A process that
    must fail closed does not rely on it: it decides itself and says so explicitly, with ``EpsilonGreedyBandit(...,
    frozen=True)`` and ``request_learning(False)``. The control plane does that, and there an unset or unrecognised
    ``CR_LEARNING_FROZEN`` means frozen (see ``control_plane/app.py`` ``_learning_mode``)."""
    import os
    if not _REQUEST_MAY_LEARN.get():
        return True
    return os.environ.get("CR_LEARNING_FROZEN", "").strip().lower() in ("1", "true", "yes", "on")


#: the ``kind`` of a persisted bandit policy in its learned-state header (learning/state.py)
POLICY_KIND = "bandit-policy"


class Arm(Protocol):
    @property
    def key(self) -> str: ...


# What ``EpsilonGreedyBandit.retract`` did. A stale observation (reset, rolled back, forgotten by retention, or older
# than the bandit remembers) is not in the learned state any more: taking it out again would remove someone else's
# evidence, so it is a counted no-op.
RETRACTED, REFUSED, STALE = "retracted", "refused", "stale"


class RetractUnsupported(ValueError):
    """This bandit has no exact way to take one observation back out (a recency-weighted mean without a ledger)."""


class Choice(NamedTuple):
    """One ε-greedy draw, with the probabilities an off-policy estimate needs.

    ``arm``: the arm served. ``mode``: ``"explore"`` when the draw took the exploration branch (which can still land on
    the greedy arm), else ``"exploit"``. ``greedy``: the arm the policy serves when it does not explore. ``p``: the
    probability that this policy serves an arm with ``arm.key`` from the state the draw saw, over both branches (the
    arm-marginal probability). ``p_candidate``: the probability of serving this particular arm object, which differs from
    ``p`` only when two declared arms share a key."""
    arm: object
    mode: str
    p: float
    p_candidate: float
    greedy: object


class EpsilonGreedyBandit:
    """Contextual ε-greedy over arms, keyed by a context string (the intent bucket).

    Optimistic initialization makes every unseen arm look maximal, so each is tried at
    least once before the policy commits — cheap exploration without tuning a schedule.
    Deterministic xorshift rng (no global ``random``) keeps runs reproducible/testable.
    """

    def __init__(self, arms: tuple, epsilon: float = 0.15, optimistic: float = 1.0,
                 seed: int = 0x9E3779B9, persist_path: str | None = None, discount: float = 0.0,
                 ledger_max_bytes: int = 20_000_000, max_age_s: float | None = None, clock=None, *,
                 scope: dict | None = None, require_approved: bool = False, frozen: bool = False):
        import threading
        import time
        self.arms = arms
        self.epsilon = epsilon
        self.optimistic = optimistic
        # discount ∈ (0,1] = constant step size (exponential recency weighting) so stale evidence
        # fades and the policy tracks a drifting best arm — the Whitepaper-v3 non-stationarity property.
        # 0 (default) = sample-average (1/n), the stationary estimator; behavior is unchanged.
        self.discount = discount
        self.stats: dict[str, dict[str, list[float]]] = {}   # ctx → arm.key → [n, mean]
        self._rng = seed & 0xFFFFFFFF
        self.persist_path = persist_path   # learned policy survives restarts if set
        # Guards stats + _rng. FastAPI runs sync endpoints in a threadpool (~40 threads)
        # over one shared bandit; without this, concurrent select/update on the shared
        # stats dict lose updates or raise "dict changed size during iteration".
        self._lock = threading.Lock()
        self._save_lock = threading.Lock()   # serializes disk writes, off the stats lock
        # this instance's kill switch; CR_LEARNING_FROZEN=1 stops every instance. ``frozen=True`` freezes it from the start,
        # before its file is read, so nothing is written even once (a caller that decides learning itself passes it)
        self.frozen = bool(frozen)
        self.refused_while_frozen = 0
        self.ledger_max_bytes = ledger_max_bytes
        self.ledger_errors = 0
        self._ledger_lock = threading.Lock()
        self._seq = 0
        self._persist_blocked = False        # set when the policy file is quarantined: it is never written over
        # The persisted policy is a versioned learned-state file (learning/state.py). ``scope`` is what it is learned for (a
        # file for another scope is not loaded); with ``require_approved`` only a file an operator approved is loaded.
        self.scope = {"learner": "EpsilonGreedyBandit", **(scope or {})}
        self.require_approved = require_approved
        self.quarantined: str | None = None  # why the file at persist_path was not loaded (it is left as it is)
        self.loaded = False                  # True when learned state was loaded from persist_path
        self._header: dict | None = None
        # Retention (off by default): a context not updated for max_age_s seconds is forgotten (a ledger "reset" from
        # source "retention"), so evidence older than the retention never decides. See expire().
        if max_age_s is not None and not (max_age_s > 0):
            raise ValueError("max_age_s must be a positive number of seconds, or None")
        self.max_age_s = max_age_s
        self.clock = clock or time.time
        self._touched: dict[str, float] = {}     # ctx → when it last changed (retention)
        self._noted_scopes: set[str] = set()
        self._learning_scope_ref: str | None = None   # the LearningScope ref the latest learning was in (file header)
        # The observations still in the learned state, by sequence number → context: only these can be retracted. A
        # reset, a rollback or retention removes theirs. Bounded: an observation older than the newest
        # max_live_observations is no longer retractable (a counted no-op), never retracted from newer evidence.
        from collections import OrderedDict
        self._live: OrderedDict[int, str] = OrderedDict()
        self.max_live_observations = 100_000
        self.stale_retractions = 0
        self.on_expire = None                    # called with the contexts retention forgot (e.g. a quality ledger's forget)
        if persist_path:
            self._load()
            self._open_ledger()
        if max_age_s is not None:
            self._init_retention()

    # ── the kill switch (learning and exploration stop; what was already learned still decides) ──
    @property
    def is_frozen(self) -> bool:
        return self.frozen or learning_frozen()

    def _rand(self) -> float:
        x = self._rng
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self._rng = x & 0xFFFFFFFF
        return self._rng / 0x100000000

    def _view(self, ctx: str) -> dict[str, list[float]]:
        """What ``_ctx`` would hold for ``ctx``, in the same order, without creating anything: choosing and reading never
        add a context (a new, scoped context would otherwise appear in the state the first time it is merely read)."""
        known = {} if self._stale(ctx) else self.stats.get(ctx, {})
        out = dict(known)
        for a in self.arms:
            out.setdefault(a.key, [0.0, self.optimistic])
        return out

    def _ctx(self, ctx: str) -> dict[str, list[float]]:
        # backfill any arms added since this context was first seen / persisted, so select,
        # update, and value() never KeyError on a new arm against an old (persisted) context.
        d = self.stats.setdefault(ctx, {})
        for a in self.arms:
            d.setdefault(a.key, [0.0, self.optimistic])
        return d

    def select(self, ctx: str):
        return self.choose(ctx).arm

    def choose(self, ctx: str) -> Choice:
        """``select`` plus the probabilities it served with (see ``Choice``). It draws from the random stream exactly as
        ``select`` always has, so a seeded run makes the same choices either way.

        The exploration branch, taken with probability ε, picks uniformly among ALL declared arms, the greedy one
        included. So an arm key k is served with probability (1-ε)·[k is greedy] + ε·(arms with key k)/m, for m declared
        arms: with m = 6 and ε = 0.12, 0.90 for the greedy arm and 0.02 for each other. While frozen ε is 0 and the
        greedy arm is certain. These are the probabilities of the sampling rule itself, exact up to the 2^-32 resolution
        of the generator, not estimates."""
        frozen = self.is_frozen
        self._expire_if_stale(ctx)
        with self._lock:
            arms = self._view(ctx)
            best = self._greedy_key(arms, frozen)
            greedy = next(a for a in self.arms if a.key == best)
            m = len(self.arms)
            if not frozen and self._rand() < self.epsilon:
                arm, mode = self.arms[int(self._rand() * m) % m], "explore"
            else:
                arm, mode = greedy, "exploit"
            eps = 0.0 if frozen else min(1.0, max(0.0, float(self.epsilon)))
            share = sum(1 for a in self.arms if a.key == arm.key) / m
            p = (1.0 - eps) * (arm.key == best) + eps * share
            p_candidate = (1.0 - eps) * (arm is greedy) + eps / m
            return Choice(arm, mode, p, p_candidate, greedy)

    def update(self, ctx: str, arm, reward: float, provenance: dict | None = None) -> int | None:
        """Record one observation. ``provenance`` (source, run_id, principal, plan_hash), or the enclosing
        ``learning.ledger.provenance(...)`` block, says who or what produced the reward. Returns the observation's
        sequence number (what ``retract(of=...)`` names), or None when it was refused (frozen)."""
        import json
        import math

        from ..learning.ledger import clean_provenance, update_mean
        # One NaN or infinite reward used to make the arm's mean NaN for good (every later update keeps it NaN), the
        # snapshot written to disk carried it across restarts, and ``max`` over values that include NaN picks an arm by
        # dictionary order. A reward that is not a finite number is a caller's defect: refuse it, learn nothing.
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise ValueError("a bandit reward must be a finite number")
        who = clean_provenance(provenance)      # refused before anything is learned
        if self.is_frozen:
            self.refused_while_frozen += 1
            return None
        if self.max_age_s is not None:
            self.expire()                   # every context past its retention, not only this one
        with self._lock:
            arms = self._ctx(ctx)
            n, mean = arms[arm.key]
            arms[arm.key] = update_mean(n, mean, reward, self.discount)
            self._seq += 1
            seq = self._seq
            self._touched[ctx] = self.clock()
            self._live[seq] = ctx
            while len(self._live) > self.max_live_observations:
                self._live.popitem(last=False)
            entry = {"seq": seq, "op": "update", "ctx": ctx, "arm": arm.key, "reward": float(reward), "discount": self.discount,
                     "optimistic": self.optimistic, "provenance": who}
            # serialize a consistent snapshot under the lock; write it to disk outside so
            # the fsync/rename never blocks concurrent select/update.
            snapshot = json.dumps(self.stats) if self.persist_path else None
        if snapshot is not None:
            self._append(entry)
            self._write_snapshot(snapshot)
        return seq

    def retract(self, ctx: str, arm, reward: float, *, of: int, provenance: dict | None = None) -> str:
        """Take one observation back out: a revoked outcome, or the old value of a corrected one. ``reward`` is the
        value that was observed and ``of`` the sequence number ``update`` returned for it.

        Only an observation still in the learned state is taken out (``RETRACTED``). One that a reset, a rollback or
        retention already removed is ``STALE``: nothing changes and nothing is written (counted in
        ``stale_retractions``), so later evidence in the context is never taken out in its place. While frozen it is
        ``REFUSED`` and counted, like an update.

        With the sample average (``discount`` 0) this is the exact inverse of ``update`` (the arm's last observation out
        leaves it unseen), recorded in the ledger as a ``retract`` so a rebuild reproduces it. A recency-weighted mean
        (``discount`` > 0) cannot be inverted from the running value: there the observation is rolled back through the
        ledger, and without a persisted ledger ``RetractUnsupported`` is raised and nothing changes."""
        import json
        import math

        from ..learning.ledger import clean_provenance, retract_mean
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise ValueError("a retracted reward must be a finite number")
        if isinstance(of, bool) or not isinstance(of, int):
            raise ValueError("retract names the observation: of= the sequence number update returned")
        who = clean_provenance(provenance)
        if self.is_frozen:
            self.refused_while_frozen += 1
            return REFUSED
        if self.discount > 0.0 and not self.persist_path:
            raise RetractUnsupported("a recency-weighted bandit (discount > 0) can take an observation back only through its "
                                     "ledger: it needs a persist_path")
        with self._lock:
            live = self._live.get(of) == ctx
        if not live:
            self.stale_retractions += 1
            return STALE
        if self.discount > 0.0:
            return RETRACTED if self.rollback(lambda e: e["seq"] == of, by="outcome revocation") == 1 else STALE
        with self._lock:
            if self._live.get(of) != ctx:                  # removed between the check and here
                self.stale_retractions += 1
                return STALE
            arms = self._ctx(ctx)
            n, mean = arms[arm.key]
            if n < 1:
                raise ValueError(f"no observation of {arm.key!r} in this context to take back")
            arms[arm.key] = retract_mean(n, mean, float(reward), self.optimistic)
            del self._live[of]
            self._seq += 1
            self._touched[ctx] = self.clock()
            entry = {"seq": self._seq, "op": "retract", "ctx": ctx, "arm": arm.key, "reward": float(reward), "of": of,
                     "optimistic": self.optimistic, "provenance": who}
            snapshot = json.dumps(self.stats) if self.persist_path else None
        if snapshot is not None:
            self._append(entry)
            self._write_snapshot(snapshot)
        return RETRACTED

    def note_scope(self, ref: str, scope: dict) -> None:
        """Record once in the ledger what a scope ref stands for (``learning.scope``), so an operator reading the policy
        file can tell which model, corpus, reward definition... a context key's ref means. Changes no learned value;
        nothing is written while frozen or without a ledger. The latest ref is also written into the policy file's header
        (``scope.learning_scope``), for an operator; it is not checked when the file is loaded, since the file keeps the
        contexts of earlier scopes too (a scoped tenant never reads them)."""
        if self.is_frozen:
            return
        self._learning_scope_ref = ref
        if not self.persist_path or ref in self._noted_scopes:
            return
        with self._lock:
            if ref in self._noted_scopes:
                return
            self._noted_scopes.add(ref)
            self._seq += 1
            entry = {"seq": self._seq, "op": "scope", "ref": ref, "scope": dict(scope)}
        self._append(entry)

    # ── retention ──
    def _init_retention(self) -> None:
        """When each context last changed, from the ledger: the time of its last update, retraction or reset, or of the
        baseline that carried it (a baseline written at rotation keeps each context's own time). A context whose time
        the ledger does not give starts counting now, never from the file's modification time, so nothing is forgotten
        at start-up for want of a timestamp. Then forget what is already older than the retention (not while frozen)."""
        from ..learning.ledger import LedgerIncomplete, read
        now = self.clock()
        seen: dict[str, float] = {}
        if self.ledger_path:
            try:
                for e in read(self.ledger_path):
                    ts = e.get("ts")
                    if e["op"] == "baseline":
                        touched = e.get("touched") or {}
                        for c in e.get("stats", {}):
                            t = touched.get(c, ts)
                            if isinstance(t, (int, float)):
                                seen[c] = float(t)
                    elif e["op"] in ("update", "retract", "reset") and e.get("ctx") is not None \
                            and isinstance(ts, (int, float)):
                        seen[e["ctx"]] = float(ts)
            except (LedgerIncomplete, OSError, ValueError, TypeError, KeyError):
                seen = {}
        with self._lock:
            self._touched = {c: seen.get(c, now) for c in self.stats}
        self.expire()

    def _stale(self, ctx: str) -> bool:
        """Whether ``ctx`` is past its retention and would be forgotten by the next write. Never while frozen: a frozen
        policy is served as it is."""
        if self.max_age_s is None or self.is_frozen:
            return False
        t = self._touched.get(ctx)
        return t is not None and t < self.clock() - self.max_age_s

    def _expire_if_stale(self, ctx: str) -> None:
        if self._stale(ctx):
            self.expire()

    def expire(self) -> list[str]:
        """Forget every context that has not changed for ``max_age_s`` seconds; return them. Each is recorded in the
        ledger as a ``reset`` from source ``retention``, its observations can no longer be retracted, and the snapshot
        is rewritten. Suspended while frozen: nothing is forgotten, in memory or on disk, and the ages keep running, so
        the first change after the freeze ends forgets what is then too old."""
        import json
        if self.max_age_s is None or self.is_frozen:
            return []
        cutoff = self.clock() - self.max_age_s
        with self._lock:
            gone = [c for c, t in self._touched.items() if t < cutoff]
            if not gone:
                return []
            entries = []
            dropped = set(gone)
            for c in gone:
                self.stats.pop(c, None)
                self._touched.pop(c, None)
                self._seq += 1
                entries.append({"seq": self._seq, "op": "reset", "ctx": c,
                                "provenance": {"source": "retention", "principal": f"max_age_s={self.max_age_s:g}"}})
            for seq in [q for q, c in self._live.items() if c in dropped]:
                del self._live[seq]
            snapshot = json.dumps(self.stats) if self.persist_path else None
        if snapshot is not None:
            for e in entries:
                self._append(e)
            self._write_snapshot(snapshot)
        if self.on_expire is not None:
            try:
                self.on_expire(gone)
            except Exception:                    # noqa: BLE001 — retention never breaks serving
                _log.warning("forgetting expired contexts in a companion learner failed", exc_info=True)
        return gone

    # ── the ledger: where each learned value came from ──
    @property
    def ledger_path(self) -> str | None:
        return f"{self.persist_path}.ledger.jsonl" if self.persist_path else None

    def _open_ledger(self) -> None:
        import json
        import os

        from ..learning.ledger import LedgerIncomplete, read
        try:
            entries = read(self.ledger_path)
        except (LedgerIncomplete, OSError):
            _log.warning("the learning ledger %s cannot be read; it is kept, and rollback will refuse until it is moved aside",
                         self.ledger_path)
            try:
                with open(self.ledger_path, "rb") as fh:
                    self._seq = sum(1 for _ in fh)
            except OSError:
                pass
            return
        self._seq = entries[-1]["seq"] if entries else 0
        if self.is_frozen or self._persist_blocked:
            return                         # frozen, or the policy is quarantined: nothing is written, the ledger included
        if not os.path.exists(self.ledger_path) and any(v[0] > 0 for arms in self.stats.values() for v in arms.values()):
            self._seq += 1                 # a policy learned before there was a ledger: that is where its history starts
            self._append({"seq": self._seq, "op": "baseline", "stats": json.loads(json.dumps(self.stats))})

    def _append(self, entry: dict) -> None:
        """Append one entry. A ledger that cannot be written never stops the serving path: it is counted and logged, and
        because the ledger then no longer reproduces the policy, rollback refuses."""
        import json
        import os
        if self._persist_blocked:          # the policy file is quarantined: its ledger is left as it is too
            return
        entry = {"ts": round(self.clock(), 3), **entry}       # the bandit's clock (wall time unless one is given)
        try:
            with self._ledger_lock:
                path = self.ledger_path
                if os.path.exists(path) and os.path.getsize(path) > self.ledger_max_bytes:
                    os.replace(path, f"{path}.1")                  # bounded: history restarts from a baseline
                    # a NEW number, taken with the snapshot: every observation the snapshot contains has a lower one, so a
                    # replay (in seq order) lets the baseline replace them and never counts one twice
                    with self._lock:
                        base = json.loads(json.dumps(self.stats))
                        touched = {c: round(t, 3) for c, t in self._touched.items() if c in base}
                        self._seq += 1
                        seq = self._seq
                    line = {"ts": entry["ts"], "seq": seq, "op": "baseline", "stats": base}
                    if touched:
                        line["touched"] = touched        # each context's own time, for retention after a rotation
                    self._write_line(path, line)
                    return                                          # the baseline already contains this observation
                self._write_line(path, entry)
        except OSError:
            self.ledger_errors += 1
            if self.ledger_errors == 1:
                _log.warning("the learning ledger %s cannot be written; learning continues, rollback will refuse", self.ledger_path)

    @staticmethod
    def _write_line(path: str, entry: dict) -> None:
        import json

        from ..platform_services import locked_append
        # one locked write, so lines from concurrent threads and processes are never lost or interleaved
        locked_append(path, json.dumps(entry, separators=(",", ":")) + "\n", mode=0o600)

    # ── undo: reset, and rollback of specific observations ──
    def reset(self, ctx: str | None = None, *, by: str) -> None:
        """Forget what was learned for one context, or for all of them. ``by`` names who asked."""
        import json
        if not by:
            raise ValueError("a reset names who asked for it")
        with self._lock:
            if ctx is None:
                self.stats = {}
                self._touched = {}
                self._live.clear()
            else:
                self.stats.pop(ctx, None)
                self._touched.pop(ctx, None)
                for seq in [q for q, c in self._live.items() if c == ctx]:
                    del self._live[seq]
            self._seq += 1
            entry = {"seq": self._seq, "op": "reset", "ctx": ctx, "provenance": {"source": "operator", "principal": str(by)[:200]}}
            snapshot = json.dumps(self.stats) if self.persist_path else None
        if snapshot is not None:
            self._append(entry)
            self._write_snapshot(snapshot)

    def rollback(self, exclude, *, by: str) -> int:
        """Take back the observations for which ``exclude(entry)`` is true and rebuild the policy without them.
        Returns how many were taken back. Raises ``LedgerIncomplete`` if the ledger does not reproduce the live policy."""
        import json

        from ..learning.ledger import LedgerIncomplete, read, rebuild, same_learning
        if not by:
            raise ValueError("a rollback names who asked for it")
        if not self.persist_path:
            raise LedgerIncomplete("a policy that is not persisted has no ledger")
        with self._ledger_lock, self._lock:
            entries = read(self.ledger_path)
            if not same_learning(rebuild(entries), self.stats):
                raise LedgerIncomplete("the ledger does not reproduce the live policy, so it cannot say what it would be without these observations")
            already = {s for e in entries if e["op"] == "rollback" for s in e.get("excluded", ())}
            chosen = [e["seq"] for e in entries if e["op"] == "update" and e["seq"] not in already and exclude(e)]
            if not chosen:
                return 0
            rebuilt = rebuild(entries, exclude=chosen)
            self._seq += 1
            self._write_line(self.ledger_path, {"seq": self._seq, "op": "rollback", "excluded": chosen,
                                                "provenance": {"source": "operator", "principal": str(by)[:200]}})
            self.stats = rebuilt
            for seq in chosen:
                self._live.pop(seq, None)
            snapshot = json.dumps(self.stats)
        self._write_snapshot(snapshot)
        return len(chosen)

    def status(self) -> dict:
        """What an operator needs to see about this learner."""
        with self._lock:
            observed = sum(int(v[0]) for arms in self.stats.values() for v in arms.values())
            return {"frozen": self.frozen or self.is_frozen, "refused_while_frozen": self.refused_while_frozen,
                    "contexts": len(self.stats), "observations": observed, "persisted": bool(self.persist_path),
                    "ledger": self.ledger_path, "ledger_errors": self.ledger_errors, "persist_blocked": self._persist_blocked,
                    "loaded": self.loaded, "quarantined": self.quarantined,
                    "approval": ((self._header or {}).get("approval") or {}).get("status")}

    # ── persistence (so learning survives restarts) ──
    def _load(self) -> None:
        """Load the persisted policy if it is a versioned learned-state file of this scope (and approved, where that is
        required). Anything else (a file written before versioned headers existed, an unreadable one, another scope, an
        unapproved one where approval is required) is quarantined: not loaded, left in place byte for byte, never written
        over, and reported (``status()["quarantined"]``, one warning, ``learning.state.quarantined()``)."""
        import math

        from ..learning import state as learned_state
        if not self.persist_path:
            return
        try:
            got = learned_state.read(self.persist_path, kind=POLICY_KIND, scope=self.scope,
                                     require_approved=self.require_approved)
        except learned_state.Quarantined as q:
            self._quarantine(q.reason)
            return
        if got is None:
            return
        raw, head = got

        def clean(v) -> list:
            # a value that is not a finite number (written before non-finite rewards were refused) is forgotten:
            # the arm starts again as unseen instead of staying NaN
            if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)):
                raise ValueError("a policy entry is not [observations, mean]")
            n, mean = v
            if not all(math.isfinite(x) for x in (n, mean)):
                _log.warning("a learned value in %s was not a finite number; that arm starts again as unseen", self.persist_path)
                return [0.0, self.optimistic]
            return [n, mean]
        try:
            loaded = {ctx: {k: clean(v) for k, v in arms.items()} for ctx, arms in raw.items()}
        except Exception as exc:      # noqa: BLE001 — the wrong shape: a damaged or foreign file
            learned_state.quarantine(self.persist_path, f"unreadable: {type(exc).__name__}")
            self._quarantine(f"unreadable: {type(exc).__name__}")
            return
        with self._lock:
            self.stats = loaded
        self._header = head
        self.loaded = True

    def _quarantine(self, why: str) -> None:
        """The file at persist_path is not loaded and never written over; learning (if on) starts blank in memory."""
        self.quarantined = why
        self._persist_blocked = True

    def save(self) -> None:
        """Write the policy to its file. Nothing is written while learning is frozen: what was learned stays on disk as it was."""
        import json
        if self.is_frozen:
            return
        with self._lock:
            snapshot = json.dumps(self.stats) if self.persist_path else None
        if snapshot is not None:
            self._write_snapshot(snapshot)

    def _write_snapshot(self, data: str) -> None:
        """Atomically write an already-serialized stats snapshot. Serialized by its own
        lock (not the stats lock) so persistence I/O stays off the learning hot path."""
        from ..learning import state as learned_state
        from ..platform_services import atomic_write
        if self._persist_blocked:
            learned_state.warn_not_persisted(self.persist_path, self.quarantined or "quarantined", learner="a bandit policy")
            return
        with self._save_lock:
            # The header keeps what the state is and who created it; what is written now is new learning, which no
            # operator has approved, whatever the file it started from was.
            head = self._header or learned_state.header(POLICY_KIND, self.scope)
            if self._learning_scope_ref is not None:     # which LearningScope the latest learning was in (informational)
                head = {**head, "scope": {**(head.get("scope") or {}), "learning_scope": self._learning_scope_ref}}
            self._header = {**head, "approval": {"status": learned_state.UNAPPROVED}}
            atomic_write(self.persist_path, learned_state.dumps(self._header, data))

    def policy(self) -> dict[str, str]:
        """Current best arm key per context — the learned policy, for inspection. A context past its retention is not in
        it (it reads as never observed, as it does for ``select``, ``greedy`` and ``value``); nothing is forgotten here."""
        with self._lock:
            return {ctx: max(a, key=lambda k: a[k][1]) for ctx, a in self.stats.items() if not self._stale(ctx)}

    def has_evidence(self, prefix: str = "") -> bool:
        """Whether any context whose key starts with ``prefix`` holds an observation (``is_observed``: n >= 1) for a
        declared arm and is not past its retention. Read only."""
        from ..learning.ledger import is_observed
        keys = {a.key for a in self.arms}
        with self._lock:
            return any(ctx.startswith(prefix) and not self._stale(ctx) and any(is_observed(v[0]) for k, v in a.items() if k in keys)
                       for ctx, a in self.stats.items())

    def observed(self, ctx: str, arms=None) -> bool:
        """Whether context ``ctx`` holds an observation (``is_observed``: n >= 1) for a declared arm (``arms``, keys;
        default: this bandit's arms) and is not past its retention. An arm a loaded file holds but that is not declared
        now is not evidence: it can never be served. Read only; one context's arms are read, whatever the size of the policy."""
        from ..learning.ledger import is_observed
        keys = [a.key for a in self.arms] if arms is None else list(arms)
        with self._lock:
            a = self.stats.get(ctx)
            return bool(a) and not self._stale(ctx) and any(is_observed(a[k][0]) for k in keys if k in a)

    def greedy(self, ctx: str):
        """The arm ``select`` serves when it does not explore: the declared arm with the highest learned mean (an unseen arm
        counts as ``optimistic``), ties going to the same arm ``select`` would take. Read only: no random draw, no context
        created, nothing counted, nothing forgotten (a context past its retention reads as never observed, as it does for
        ``select``). This is what an inspection path (EXPLAIN, a dry run) reports."""
        frozen = self.is_frozen
        with self._lock:
            best = self._greedy_key(self._view(ctx), frozen)
            return next(a for a in self.arms if a.key == best)

    def _greedy_key(self, known: dict, frozen: bool = False) -> str:
        """The one ranking rule ``choose`` and ``greedy`` share: the declared arm with the highest learned mean (an arm not
        yet in ``known`` counts as ``optimistic``), ties going to the first in the context's stored order, then declared
        order. Only DECLARED arms rank: a persisted file may still name an arm that has since been removed (or never
        existed), and ranking it made select() raise as soon as its mean was the highest.

        While ``frozen``, only arms with at least one observation (``learning.ledger.is_observed``) rank, when there is
        one: nothing more will be learned, so an arm never observed would be served for good on its optimistic prior
        alone. With no observed arm the rule is as above."""
        from ..learning.ledger import is_observed
        declared = {a.key for a in self.arms}
        order = [k for k in known if k in declared] + [a.key for a in self.arms if a.key not in known]
        if frozen:
            seen = [k for k in order if k in known and is_observed(known[k][0])]
            order = seen or order
        return max(order, key=lambda k: known[k][1] if k in known else self.optimistic)

    def value(self, ctx: str, arm_key: str) -> tuple[int, float]:
        """(observations, mean) for one arm in one context; a declared arm never observed there is ``(0, optimistic)``.
        Read only: it does not create the context (reading used to, so an EXPLAIN changed the learned state it showed).
        An arm that is neither declared nor stored raises ``KeyError``, as before. A context past its retention reads as
        never observed (while learning); nothing is forgotten by reading."""
        with self._lock:
            a = None if self._stale(ctx) else self.stats.get(ctx, {}).get(arm_key)
            if a is None:
                if not any(x.key == arm_key for x in self.arms):
                    raise KeyError(arm_key)
                return 0, self.optimistic
            return int(a[0]), a[1]
