"""Context planning building blocks. Today: dependency closure (see docs/dependency-closure.md)."""
from .closure import (
    DEFAULT_HOPS, NEVER_IN_CLOSURE, ClosureProvider, ExplicitEdgeClosure, all_dependencies, depends_on_from_edges,
    verify_dependencies,
)

__all__ = [
    "DEFAULT_HOPS", "NEVER_IN_CLOSURE", "ClosureProvider", "ExplicitEdgeClosure", "all_dependencies",
    "depends_on_from_edges", "verify_dependencies",
]
