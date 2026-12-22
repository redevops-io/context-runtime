"""Consume Discovery receipts as a final tie-break, never as authorization.

The trusted caller supplies the current scope (including effective authorization,
strategy versions and workload), a stable candidate identifier function and an
independent verifier. The verifier must return the reviewer's authenticated ID
for the exact canonical bytes, or None on any failure including revocation.
Never derive these dependencies from the proposal or the receipt itself.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING

from ..types import Candidate, Goal

if TYPE_CHECKING:
    from ..learning.scope import LearningScope

_FIELDS = frozenset("schema evidence_id scope candidate baseline objectives support pending "
                    "violations as_of status reviewer".split())


@dataclass(frozen=True)
class EvidenceReview:
    payload: bytes
    verify: Callable[[bytes], str | None]
    identify: Callable[[Candidate], str]
    scope_for: Callable[[Goal, str], LearningScope]
    reviewers: frozenset[str]
    objectives: frozenset[str]
    min_support: int
    max_age_seconds: int
    now: int

    def preference(self, tied: list[Candidate], goal: Goal, context: str) -> tuple[int, str] | None:
        """Return a unique supported challenger to tied[0], else abstain."""
        if len(tied) < 2:
            return None
        try:
            d = json.loads(self.payload)
            if type(d) is not dict or d.keys() != _FIELDS:
                return None
            if json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() != self.payload:
                return None
            if d["schema"] != "discovery.learning.v1" or d["status"] != "qualified":
                return None
            if d["scope"] != self.scope_for(goal, context).ref:
                return None
            if not all(type(d[k]) is str and d[k].strip() for k in ("baseline", "candidate", "reviewer", "evidence_id")):
                return None
            counts = (d["pending"], d["violations"], d["support"], d["as_of"],
                      self.min_support, self.max_age_seconds, self.now)
            if not all(type(n) is int and n >= 0 for n in counts):
                return None
            if d["pending"] or d["violations"] or not d["support"] >= self.min_support > 0:
                return None
            if not 0 <= self.now - d["as_of"] <= self.max_age_seconds:
                return None
            metrics = d["objectives"]
            if type(metrics) is not dict or metrics.keys() != self.objectives:
                return None
            if not all(type(n) in (int, float) and math.isfinite(n) and n >= 0 for n in metrics.values()):
                return None
            if sum(v > 0 for v in metrics.values()) < 2:
                return None
            if d["reviewer"] in (d["candidate"], d["baseline"]):
                return None
            if d["reviewer"] not in self.reviewers or self.verify(self.payload) != d["reviewer"]:
                return None
            ids = [self.identify(c) for c in tied]
            if len(set(ids)) != len(ids) or d["baseline"] != ids[0] or d["candidate"] == ids[0]:
                return None
            return ids.index(d["candidate"]), d["evidence_id"]
        except Exception:
            # Evidence is optional. A verifier outage cannot authorize a change.
            return None
