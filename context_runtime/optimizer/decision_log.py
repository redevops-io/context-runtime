"""Decision logging for the online selector — default off.

``BanditOptimizer(decision_log=DecisionLog(sink))`` writes one **decision record** per ``select`` call, before the plan
is returned (so before any outcome exists), and one **outcome record** per outcome reported against it, joined by a
random ``decision_id``. The served choice is never affected: the log reads the state the optimizer already computed and
draws nothing from the optimizer's random stream. Optional **shadow candidates** record what other configurations
(today: another ε) would have done on the same state, each with its own random stream; their probabilities are kept
under ``shadow`` and never written into the served ``p``.

This is evidence collection, not learning. ``Runtime(learning=True)`` does not turn it on; only an explicit
``decision_log=`` does. The learning kill switch (``CR_LEARNING_FROZEN`` / the bandit's ``.frozen``) does not stop it:
frozen decisions are still logged, marked ``frozen: true``.

Privacy: records carry digests and references only — a (salted) sha256 of the selection context, plan keys
(``method[:strategy]:tier``), numbers. Never the goal text, the retrieved content or the raw context string. See
``docs/decision-log.md``.

A sink is any callable taking one plain ``dict``. A sink that raises never reaches the serving path: the error is
counted (``DecisionLog.errors``) and logged once. ``MemoryDecisionStore`` and ``JsonlDecisionStore`` are reference
sinks with a retention limit and deletion by tenant and by decision id.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import secrets
import threading
import time
from collections.abc import Callable, Iterable
from typing import Protocol

_log = logging.getLogger("context_runtime.decision_log")

#: Version of the record layout below.
SCHEMA = "cr.decision-log/1"

PENDING = "PENDING"
UNVERIFIED = "UNVERIFIED"
VERIFIED_SUCCESS = "VERIFIED_SUCCESS"
VERIFIED_FAILURE = "VERIFIED_FAILURE"
CENSORED = "CENSORED"
OUTCOME_STATUSES = (PENDING, UNVERIFIED, VERIFIED_SUCCESS, VERIFIED_FAILURE, CENSORED)
#: Statuses that may carry a reward. PENDING and CENSORED never do (a missing outcome is not a zero reward).
_REWARDED = (UNVERIFIED, VERIFIED_SUCCESS, VERIFIED_FAILURE)


class DecisionSink(Protocol):
    def __call__(self, record: dict) -> None: ...


def context_digest(context: str, salt: str = "") -> str:
    """sha256 of the selection context, salted. Contexts are intent buckets (a small vocabulary), so an unsalted digest
    can be reversed by trying the bucket names: pass a secret ``salt`` if the bucket names themselves are sensitive."""
    return "sha256:" + hashlib.sha256(f"{salt}\x00{context}".encode()).hexdigest()


def _digest(obj) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


class DecisionLog:
    """Builds decision and outcome records and hands them to ``sink``.

    ``tenant``: an opaque reference stored on every record (for deletion by tenant); never a user identifier.
    ``salt``: mixed into the context digest. ``shadow``: candidate configurations, e.g. ``[{"name": "eps-0.05",
    "epsilon": 0.05}]``. ``shadow_seed``: seeds the candidates' own random stream. ``clock``: seconds since the epoch
    (injectable for tests)."""

    def __init__(self, sink: DecisionSink, *, tenant: str | None = None, salt: str = "",
                 shadow: Iterable[dict] = (), shadow_seed: int = 0, clock: Callable[[], float] = time.time):
        self.sink = sink
        self.tenant = tenant
        self.salt = salt
        self.shadow = tuple(self._check_candidate(c) for c in shadow)
        self._shadow_rng = random.Random(shadow_seed)
        self.clock = clock
        self.errors = 0
        self._lock = threading.Lock()

    @staticmethod
    def _check_candidate(c: dict) -> dict:
        if not c.get("name"):
            raise ValueError("a shadow candidate needs a name")
        eps = c.get("epsilon")
        if not isinstance(eps, (int, float)) or isinstance(eps, bool) or not 0.0 <= eps <= 1.0:
            raise ValueError(f"shadow candidate {c['name']!r}: epsilon must be a number in [0, 1]")
        unknown = set(c) - {"name", "epsilon"}
        if unknown:
            raise ValueError(f"shadow candidate {c['name']!r}: unsupported keys {sorted(unknown)}")
        return {"name": str(c["name"]), "epsilon": float(eps)}

    # ── emitting ──
    def _emit(self, record: dict) -> bool:
        try:
            self.sink(record)
            return True
        except Exception:                                    # noqa: BLE001 — a log never breaks serving
            self._emit_failed()
            return False

    def _emit_failed(self) -> None:
        """Count a lost record; warn the first time only."""
        with self._lock:
            self.errors += 1
            first = self.errors == 1
        if first:
            _log.warning("the decision log failed; serving continues, records are being lost", exc_info=True)

    def new_decision_id(self) -> str:
        return "d-" + secrets.token_hex(12)                  # random: never derived from content

    def shadow_choices(self, arms: list[str], greedy_i: int, frozen: bool) -> list[dict]:
        """What each shadow candidate would serve on this state, with the probability it would serve each arm. Uses
        only this log's own random stream."""
        m = len(arms)
        out = []
        for c in self.shadow:
            eps = 0.0 if frozen else c["epsilon"]
            probs = [(1.0 if i == greedy_i else 0.0) if (m == 1 or eps <= 0.0)
                     else ((1.0 - eps) if i == greedy_i else eps / (m - 1)) for i in range(m)]
            r = self._shadow_rng.random()
            if m > 1 and r < eps:
                others = [i for i in range(m) if i != greedy_i]
                chosen_i, mode = others[self._shadow_rng.randrange(len(others))], "explore"
            else:
                chosen_i, mode = greedy_i, "exploit"
            by_arm: dict[str, float] = {}
            for a, q in zip(arms, probs, strict=True):
                by_arm[a] = by_arm.get(a, 0.0) + q
            out.append({"name": c["name"], "epsilon": c["epsilon"], "arm": arms[chosen_i], "mode": mode,
                        "p": round(by_arm[arms[chosen_i]], 6), "p_candidate": round(probs[chosen_i], 6),
                        "probs": {a: round(q, 6) for a, q in by_arm.items()}})
        return out

    def decision(self, *, decision_id: str, context: str, eligible: list[dict], served: dict, policy_version: str,
                 shadow: list[dict] | None = None) -> bool:
        """Emit a decision record. ``eligible``: one entry per eligible candidate, ``{"arm", "prior", "n", "mean"}``.
        ``served``: ``arm, mode, p, p_candidate, p_basis, epsilon, discount, frozen``."""
        rec = {"schema": SCHEMA, "kind": "decision", "decision_id": decision_id, "at": round(self.clock(), 3),
               "tenant": self.tenant, "context_digest": context_digest(context, self.salt),
               "eligible": eligible, "m": len(eligible), **served, "policy_version": policy_version}
        if shadow:
            rec["shadow"] = shadow
        return self._emit(rec)

    def outcome(self, decision_id: str, status: str, *, reward: float | None = None, reason: str | None = None,
                abstained: bool = False) -> bool:
        """Emit an outcome record for ``decision_id``. PENDING and CENSORED never carry a reward; CENSORED needs a
        ``reason``; an abstained decision has no served-arm reward. Invalid input raises ``ValueError`` (a caller's
        defect, raised before anything is written)."""
        if status not in OUTCOME_STATUSES:
            raise ValueError(f"unknown outcome status {status!r}")
        if status == CENSORED and not reason:
            raise ValueError("a CENSORED outcome needs a reason")
        if reward is not None and (status not in _REWARDED or abstained):
            raise ValueError(f"a {status}{' abstained' if abstained else ''} outcome carries no reward")
        if reward is not None:
            reward = float(reward)
        rec = {"schema": SCHEMA, "kind": "outcome", "decision_id": decision_id, "at": round(self.clock(), 3),
               "tenant": self.tenant, "status": status, "reward": reward, "abstained": bool(abstained)}
        if reason:
            rec["reason"] = str(reason)
        return self._emit(rec)


def policy_version(params: dict) -> str:
    """A digest of the optimizer's parameters and the code version: changes whenever either does."""
    from .. import __version__
    return _digest({"code": __version__, **params})


# ── reference sinks ─────────────────────────────────────────────────────────────────────────────────────────────────────

def outcome_status(records: Iterable[dict], decision_id: str) -> str:
    """The latest outcome status for ``decision_id``; ``PENDING`` when none was reported."""
    status = PENDING
    for r in records:
        if r.get("kind") == "outcome" and r.get("decision_id") == decision_id:
            status = r["status"]
    return status


class _Retention:
    """Retention and deletion over a list of records. A deleted decision takes its outcomes with it."""

    max_age_s: float | None
    clock: Callable[[], float]

    def _expired(self, rec: dict, now: float) -> bool:
        return self.max_age_s is not None and rec.get("at", now) < now - self.max_age_s

    @staticmethod
    def _without(records: list[dict], drop) -> list[dict]:
        gone = {r["decision_id"] for r in records if r.get("kind") == "decision" and drop(r)}
        return [r for r in records if not (drop(r) or r.get("decision_id") in gone)]


class MemoryDecisionStore(_Retention):
    """In-memory sink. ``max_age_s``: records older than this are removed by ``purge_expired`` (and on every write)."""

    def __init__(self, *, max_age_s: float | None = None, clock: Callable[[], float] = time.time):
        self.max_age_s = max_age_s
        self.clock = clock
        self._records: list[dict] = []
        self._lock = threading.Lock()

    def __call__(self, record: dict) -> None:
        with self._lock:
            self._records.append(json.loads(json.dumps(record)))     # a plain-data copy, as a remote sink would see it
        if self.max_age_s is not None:
            self.purge_expired()

    def records(self) -> list[dict]:
        with self._lock:
            return list(self._records)

    def purge_expired(self) -> int:
        now = self.clock()
        return self._rewrite(lambda r: self._expired(r, now))

    def delete_by_tenant(self, tenant: str) -> int:
        return self._rewrite(lambda r: r.get("tenant") == tenant)

    def delete_by_decision_id(self, decision_id: str) -> int:
        return self._rewrite(lambda r: r.get("decision_id") == decision_id)

    def _rewrite(self, drop) -> int:
        with self._lock:
            before = len(self._records)
            self._records = self._without(self._records, drop)
            return before - len(self._records)


class JsonlDecisionStore(_Retention):
    """Append-only JSON Lines sink (file mode 0600). Retention and deletion rewrite the file atomically."""

    def __init__(self, path: str, *, max_age_s: float | None = None, clock: Callable[[], float] = time.time):
        self.path = path
        self.max_age_s = max_age_s
        self.clock = clock
        self._lock = threading.Lock()

    def __call__(self, record: dict) -> None:
        from ..platform_services import locked_append
        with self._lock:
            locked_append(self.path, json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n", mode=0o600)

    def records(self) -> list[dict]:
        try:
            with open(self.path, encoding="utf-8") as fh:
                return [json.loads(line) for line in fh if line.strip()]
        except FileNotFoundError:
            return []

    def purge_expired(self) -> int:
        now = self.clock()
        return self._rewrite(lambda r: self._expired(r, now))

    def delete_by_tenant(self, tenant: str) -> int:
        return self._rewrite(lambda r: r.get("tenant") == tenant)

    def delete_by_decision_id(self, decision_id: str) -> int:
        return self._rewrite(lambda r: r.get("decision_id") == decision_id)

    def _rewrite(self, drop) -> int:
        with self._lock:
            before = self.records()
            kept = self._without(before, drop)
            if len(kept) == len(before):
                return 0
            tmp = f"{self.path}.tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n" for r in kept)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
            return len(before) - len(kept)
