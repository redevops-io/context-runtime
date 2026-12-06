"""Context planning building blocks. Today: dependency closure (see docs/dependency-closure.md)."""
from .closure import (
    CORE_ORIENTATION, DEFAULT_HOPS, NEVER_IN_CLOSURE, ClosureProvider, EdgeDependencies, ExcludedEdge,
    ExplicitEdgeClosure, Orientation, all_dependencies, dependencies_from_edges, verify_dependencies,
)

__all__ = [
    "CORE_ORIENTATION", "DEFAULT_HOPS", "NEVER_IN_CLOSURE", "ClosureProvider", "EdgeDependencies", "ExcludedEdge",
    "ExplicitEdgeClosure", "Orientation", "all_dependencies", "dependencies_from_edges", "verify_dependencies",
]
