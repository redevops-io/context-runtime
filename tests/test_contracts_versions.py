"""The published logic versions (``VERIFIER_VERSION``, ``RULE_EXTRACTOR_VERSION``, ``LINKER_VERSION``) are digit-free and change
exactly when their rules change: every confirmation's binding includes the verifier version and every decision names all three,
so a rule change that keeps the old version would silently reuse confirmations and caches made under other rules, and a bump
without a rule change would void them for nothing.

When this test fails because a rules module changed: bump the matching version (the next logic revision, spelled with
runtime-contracts ``resolved.digit_free``) and pin the new pair below."""
from __future__ import annotations

import hashlib
import inspect

from graph_require import require

require("runtime_contracts.graph.resolved")

from runtime_contracts.graph.resolved import digit_spelled, free_text_problem  # noqa: E402

from context_runtime import contracts as C  # noqa: E402
from context_runtime.contracts import extract, link, proposals, terms, text, verify  # noqa: E402

#: (version, sha256 of the rules' source) pairs that have shipped; a new pair is added with every bump.
PINNED = {
    "verifier": {"verifier-qc": "e7f6c9f3d3a8d258b5167504c487ecbdf9f8ab1f500e455d8d80e07719092000"},
    "extractor": {"extractor-qb": "afc5815689b98fcead965cf953717f91fcfe4897003c5cb558940f6149993719"},
    "linker": {"linker-qb": "d0b4a25a5e3bbd26e00f134c9802230b88069e9e260f00ac41704d8508bebb36"},
    # the term extraction and "cannot change slot X" predicate (context_runtime.contracts.terms); the gate that applies it
    # runs after the verifier's classification, so a change of it never re-keys the recorded model answers
    "terms": {"terms-qa": "39596f73c05b35488a6bb7513da2e301fa547eb9a13154768306420a9e904f69"},
}


def _digest(*modules) -> str:
    return hashlib.sha256("".join(inspect.getsource(m) for m in modules).encode("utf-8")).hexdigest()


def test_the_versions_are_digit_free_logic_revisions():
    for name, version in (("verifier", C.VERIFIER_VERSION), ("extractor", C.RULE_EXTRACTOR_VERSION),
                          ("linker", C.LINKER_VERSION), ("terms", terms.TERM_EXTRACTOR_VERSION)):
        assert not free_text_problem(version), version
        assert version.startswith(name + "-") and digit_spelled(version.split("-", 1)[1]).isdigit(), version


def test_a_rule_change_bumps_its_version():
    got = {"verifier": (C.VERIFIER_VERSION, _digest(verify, proposals)),
           "extractor": (C.RULE_EXTRACTOR_VERSION, _digest(extract, text)),
           "linker": (C.LINKER_VERSION, _digest(link)),
           "terms": (terms.TERM_EXTRACTOR_VERSION, _digest(terms))}
    for name, (version, digest) in got.items():
        assert PINNED[name].get(version) == digest, (
            f"the {name} rules changed (sha256 {digest}) but {name} version {version!r} pins another digest: bump the version "
            "and pin the new pair, or revert the rule change")
