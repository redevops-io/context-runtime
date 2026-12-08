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
from context_runtime.contracts import (confirm, context, extract, graph, link, proposals, relations, resolve, scope,  # noqa: E402
                                       source_verify, text, unread, verify, wire)
from runtime_contracts.graph import decision as rc_decision, resolved as rc_resolved, typed_value as rc_typed  # noqa: E402
from runtime_contracts.graph import validate_resolved as rc_validate  # noqa: E402

#: (version, sha256 of the rules' source) pairs that have shipped; a new pair is added with every bump.
PINNED = {
    "verifier": {"verifier-qc": "e7f6c9f3d3a8d258b5167504c487ecbdf9f8ab1f500e455d8d80e07719092000"},
    "extractor": {"extractor-qb": "afc5815689b98fcead965cf953717f91fcfe4897003c5cb558940f6149993719",
                  "extractor-qc": "48ab30c90b15125518b18b7fd1256722abc10c99f655e022572cfd6c08018143",
                  "extractor-qd": "4214905df3f32b76ecc59fc543e89aa13e05df4c5cc70094c767cec99370abf2"},
    "linker": {"linker-qb": "d0b4a25a5e3bbd26e00f134c9802230b88069e9e260f00ac41704d8508bebb36",
               "linker-qc": "d0b4a25a5e3bbd26e00f134c9802230b88069e9e260f00ac41704d8508bebb36"},
    "resolver": {"resolver-qa": "23478a161230d83c88d507995c5faab7971774ffef9fddf7c75d415a89f6ee14",
                 "resolver-qb": "b4653d9bc145e9c8397f9d9c864751c8a99aa2ae0d705bb9d72ece4053104359"},
}


def _digest(*modules) -> str:
    return hashlib.sha256("".join(inspect.getsource(m) for m in modules).encode("utf-8")).hexdigest()


def test_the_versions_are_digit_free_logic_revisions():
    for name, version in (("verifier", C.VERIFIER_VERSION), ("extractor", C.RULE_EXTRACTOR_VERSION),
                          ("linker", C.LINKER_VERSION), ("resolver", context.RESOLVER_VERSION)):
        assert not free_text_problem(version), version
        assert version.startswith(name + "-") and digit_spelled(version.split("-", 1)[1]).isdigit(), version


def test_a_rule_change_bumps_its_version():
    got = {"verifier": (C.VERIFIER_VERSION, _digest(verify, proposals)),
           "extractor": (C.RULE_EXTRACTOR_VERSION, _digest(extract, text)),
           "linker": (C.LINKER_VERSION, _digest(link)),
           # N4: the resolver's own logic and the pinned runtime-contracts rules it builds facts with
           "resolver": (context.RESOLVER_VERSION, _digest(resolve, scope, context, confirm, relations, source_verify, unread, wire, graph,
                                                          rc_resolved, rc_typed, rc_decision, rc_validate))}
    for name, (version, digest) in got.items():
        assert PINNED[name].get(version) == digest, (
            f"the {name} rules changed (sha256 {digest}) but {name} version {version!r} pins another digest: bump the version "
            "and pin the new pair, or revert the rule change")
