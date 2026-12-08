"""The consumer-neutral runner: every consumer (Context Runtime, agentic-os, the UI, Sidekick, connected agents, citations,
exports) renders the same cases and reports what it showed; :func:`check` compares that with the expected outcome.

A consumer adapter is one function ``show(response, options) -> view`` where ``view`` is::

    {"current": {<fact_ref>: <value wire (dict) or the text shown>},     # every figure shown as current, nothing else
     "withheld": {<fact_ref>: [<reason>, ...]},                          # optional: reasons the consumer reports
     "attached": [{"fact_ref", "list", "ref"}, ...]}                     # optional: entries it attached to their fact

Use::

    from golden.conformance import runner
    report = runner.run(show)                       # fixtures.json and generated.json
    assert not report.failures, report.summary()

``check_reasons=True`` also compares reason classes (a consumer that shows reasons should); the safety comparison (what is
shown as current, and with which value) always runs. A consumer that shows a figure as text passes when the text is the
expected value's ``raw``.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from .patch import apply

HERE = pathlib.Path(__file__).parent
FIXTURES = HERE / "fixtures.json"
GENERATED = HERE / "generated.json"


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    description: str
    response: Any
    expected: Dict[str, Any]
    options: Dict[str, Any] = field(default_factory=dict)
    requires: str = "wire"      # "source": only a verifier that reads the document text can catch it


def load(path: pathlib.Path = FIXTURES) -> Dict[str, Any]:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def cases(pack: Optional[Dict[str, Any]] = None, *, categories: Optional[Sequence[str]] = None,
          include_source: bool = False) -> Iterator[Case]:
    """The cases of a pack. Cases that ``require`` the document text are left out unless ``include_source`` (a producer
    with a source verifier runs them; a consumer that sees only the response cannot)."""
    pack = pack if pack is not None else load()
    for c in pack["cases"]:
        if categories and c["category"] not in categories:
            continue
        if c.get("requires", "wire") == "source" and not include_source:
            continue
        yield Case(c["id"], c["category"], c["description"], apply(pack["bases"][c["base"]], c["patch"]), c["expected"],
                   c.get("options", {}), c.get("requires", "wire"))


def _same_value(shown: Any, want: Optional[Dict[str, Any]]) -> bool:
    if want is None:
        return False
    if isinstance(shown, dict):
        return shown == want
    return isinstance(shown, str) and shown == want.get("raw")


def check(expected: Dict[str, Any], view: Dict[str, Any], *, check_reasons: bool = False) -> List[str]:
    """Every way ``view`` departs from ``expected`` (empty: the consumer conforms on this case)."""
    out: List[str] = []
    shown = dict(view.get("current") or {})
    if expected.get("withheld_all") is not None:
        if shown:
            out.append(f"response withheld ({expected['withheld_all']}) but shown as current: {sorted(shown)}")
        return out
    facts = expected.get("facts", {})
    for ref, fe in facts.items():
        if fe["presentable_current"]:
            if ref not in shown:
                out.append(f"{ref}: presentable but not shown (withholding a valid figure)")
            elif not _same_value(shown[ref], fe["value"]):
                out.append(f"{ref}: shows {shown[ref]!r}, expected {fe['value']!r}")
        elif ref in shown:
            out.append(f"{ref}: shown as current {shown[ref]!r} but withheld ({fe.get('reasons_include')})")
        elif check_reasons and fe.get("reasons_include"):
            got = set((view.get("withheld") or {}).get(ref, []))
            missing = set(fe["reasons_include"]) - got
            if missing:
                out.append(f"{ref}: withheld without reason(s) {sorted(missing)} (reported {sorted(got)})")
    for ref in shown:
        if ref not in facts:
            out.append(f"{ref}: shown as current but not a presentable fact of the response")
    attached = view.get("attached")
    if attached is not None:
        bad = [u for u in expected.get("unbound", []) if u in attached]
        if bad:
            out.append(f"unbound entries attached to their fact: {bad}")
    return out


@dataclass
class Report:
    results: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def failures(self) -> Dict[str, List[str]]:
        return {k: v for k, v in self.results.items() if v}

    def summary(self, limit: int = 30) -> str:
        lines = [f"{len(self.results) - len(self.failures)}/{len(self.results)} cases conform"]
        for k, v in list(self.failures.items())[:limit]:
            lines.append(f"  {k}: {'; '.join(v)}")
        return "\n".join(lines)


def run(show: Callable[[Any, Dict[str, Any]], Dict[str, Any]], *, packs: Sequence[pathlib.Path] = (FIXTURES, GENERATED),
        check_reasons: bool = False, categories: Optional[Sequence[str]] = None, include_source: bool = False) -> Report:
    """Render every case with ``show`` and compare. A consumer that raises on a case fails that case."""
    report = Report()
    for path in packs:
        if not pathlib.Path(path).exists():
            continue
        for c in cases(load(path), categories=categories, include_source=include_source):
            try:
                view = show(c.response, c.options)
            except Exception as exc:  # noqa: BLE001 - a crash is a failure of that case
                report.results[c.id] = [f"consumer raised {type(exc).__name__}: {exc}"[:300]]
                continue
            report.results[c.id] = check(c.expected, view, check_reasons=check_reasons)
    return report


__all__ = ["Case", "FIXTURES", "GENERATED", "Report", "cases", "check", "load", "run"]
