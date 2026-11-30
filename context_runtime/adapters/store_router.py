"""HopRouterRetriever — dispatch by knowledge representation (SPEC §4.5).

The control plane's per-query decision made physical, routing by knowledge representation:
``method="graph"`` → the graph retriever (HippoRAG / SimGraph); ``method="temporal"`` → the
bi-temporal store; ``method="community"`` → the community retriever; ``analytical`` methods
(``sql``/``mongo``/``elastic``/``logs``/``api``) → the analytical retriever; ``multimodal`` methods
(``image``/``colpali``/``video``) → the multimodal retriever; document methods → the single-hop
retriever. Itself a RetrieverPlugin, so the runtime holds ONE retriever and the planner's method
choice routes transparently underneath.

**The graph family** is three separate bindings, never one silently standing in for another:
``graph`` -> the reasoning-graph retriever (HippoRAG / SimGraph); ``cypher`` / ``gremlin`` -> a ``property_graph``
retriever that DECLARES that method in its ``info().capabilities``; ``graph.closure`` -> a ``graph_closure`` retriever (an
``aos.graph/v1`` provider). A graph-family method with nothing bound to it fails loudly (or abstains) exactly like an unbound
analytical method. It used to fall through to the document retriever, so a graph backend bound to ``cypher`` or ``gremlin``
was silently bypassed and a ``cypher`` plan was answered by BM25.

**Graceful vs. dangerous fallback.** The graph/community/temporal slots fall back to single-hop when
unwired — safe, because they're still *document* retrieval over the same corpus. The analytical and
multimodal slots do NOT: silently answering "how many incidents last quarter" with a BM25 keyword
match is worse than an honest failure. So an unbound analytical/multimodal route **fails loudly**
(``UnboundRepresentationError``) by default, or explicitly abstains (empty result) when
``on_unbound="abstain"`` — it never substitutes lexical hits for an analytical answer.
"""
from __future__ import annotations

from ..types import Hit, PluginInfo, Retrieval

_GRAPH_METHODS = {"graph"}
_PROPERTY_GRAPH_METHODS = {"cypher", "gremlin"}    # served only by a retriever that declares the method
_GRAPH_CLOSURE_METHODS = {"graph.closure"}
_COMMUNITY_METHODS = {"community"}
_TEMPORAL_METHODS = {"temporal"}
# these two must never silently degrade to lexical retrieval:
_ANALYTICAL_METHODS = {"sql", "mongo", "elastic", "logs", "api"}
_MULTIMODAL_METHODS = {"image", "colpali", "video"}
# lexical / semantic retrieval over the document corpus: the router's graceful fallback. ("" is the default method of a bare search.)
_DOCUMENT_METHODS = {"vector", "bm25", "hybrid", "file", "code", ""}


class UnboundRepresentationError(RuntimeError):
    """Raised when the planner routes to a representation whose backend isn't wired and for which a
    lexical fallback would be a silent, wrong substitution (analytical / multimodal)."""


class UnknownRetrievalMethodError(UnboundRepresentationError):
    """The method is not one this router serves at all (a typo, or a method of another engine). It is never answered from the document
    retriever. ``on_unbound="abstain"`` makes it return no hits, like an unbound method."""


class HopRouterRetriever:
    def __init__(self, single_hop, graph, community=None, temporal=None,
                 analytical=None, multimodal=None, on_unbound: str = "raise",
                 property_graph=None, graph_closure=None):
        self.single_hop = single_hop      # RetrieverPlugin: bm25/vector/hybrid (document)
        self.graph = graph                # RetrieverPlugin: graph/multi-hop
        self.property_graph = property_graph  # RetrieverPlugin declaring "cypher" and/or "gremlin" (optional)
        self.graph_closure = graph_closure    # a GraphClosureRetriever over an aos.graph/v1 provider (optional)
        self.community = community          # RetrieverPlugin: community/global (optional)
        self.temporal = temporal            # RetrieverPlugin: bi-temporal facts (optional)
        self.analytical = analytical        # RetrieverPlugin: text-to-SQL / structured (optional)
        self.multimodal = multimodal        # RetrieverPlugin: image/video/colpali (optional)
        if on_unbound not in ("raise", "abstain"):
            raise ValueError("on_unbound must be 'raise' or 'abstain'")
        self.on_unbound = on_unbound

    def _unbound(self, method: str) -> list[Hit]:
        """No backend for a non-lexical representation. Fail loudly, or abstain — never fall to BM25."""
        if self.on_unbound == "abstain":
            return []
        slot = ("property_graph=" if method in _PROPERTY_GRAPH_METHODS else
                "graph_closure=" if method in _GRAPH_CLOSURE_METHODS else
                "graph=" if method in _GRAPH_METHODS else "analytical=/multimodal=")
        raise UnboundRepresentationError(
            f"retrieval method '{method}' needs a backend that isn't wired; "
            f"refusing to substitute lexical (BM25) results. Bind one on the HopRouterRetriever "
            f"({slot}), or construct it with on_unbound='abstain' to return no hits."
        )

    def is_bound(self, method: str, tenant: str | None = None) -> bool:
        """Can this router serve ``method`` without failing loudly? Document methods always can; a graph-family method needs
        its binding (and, for ``graph.closure``, a graph for ``tenant``). The planner uses it so it does not plan a method
        that would only fail at execution."""
        if method in _PROPERTY_GRAPH_METHODS:
            return self.property_graph is not None and method in self._declared(self.property_graph)
        if method in _GRAPH_CLOSURE_METHODS:
            state = getattr(self.graph_closure, "graph_state", None)
            return state is not None and state(tenant) is not None
        return True

    @staticmethod
    def _declared(retriever) -> frozenset:
        info = getattr(retriever, "info", None)
        return frozenset(info().capabilities) if info is not None else frozenset()

    def graph_state(self, tenant: str | None = None):
        """The identity of the graph a ``graph.closure`` plan would read for ``tenant`` (None: no graph)."""
        state = getattr(self.graph_closure, "graph_state", None)
        return state(tenant) if state is not None else None

    def search_with_receipt(self, query: str, k: int, method: str = "graph.closure", *, tenant: str | None = None):
        """Hits and a receipt (provider, snapshot, query, parameters digest, exact, complete) for a ``graph.closure`` search."""
        if self.graph_closure is None or method not in _GRAPH_CLOSURE_METHODS:
            return self._unbound(method), {}
        return self.graph_closure.search_with_receipt(query, k, method, tenant=tenant)

    def search(self, query: str, k: int, method: Retrieval = "hybrid") -> list[Hit]:
        if method in _COMMUNITY_METHODS and self.community is not None:
            return self.community.search(query, k, method)
        if method in _GRAPH_METHODS:
            if self.graph is None:
                return self._unbound(method)
            return self.graph.search(query, k, method)
        if method in _PROPERTY_GRAPH_METHODS:
            # served only by a retriever that DECLARES this method; never by the document retriever
            if self.property_graph is None or method not in self._declared(self.property_graph):
                return self._unbound(method)
            return self.property_graph.search(query, k, method)
        if method in _GRAPH_CLOSURE_METHODS:
            if self.graph_closure is None:
                return self._unbound(method)
            return self.graph_closure.search(query, k, method)
        if method in _TEMPORAL_METHODS and self.temporal is not None:
            hits = self.temporal.search(query, k, method)
            if hits:                        # a populated bi-temporal store answered
                return hits
            # unpopulated store / no temporal fact matched → fall back to single-hop (still document)
        if method in _ANALYTICAL_METHODS:
            if self.analytical is None:
                return self._unbound(method)
            return self.analytical.search(query, k, method)
        if method in _MULTIMODAL_METHODS:
            if self.multimodal is None:
                return self._unbound(method)
            return self.multimodal.search(query, k, method)
        if method not in _DOCUMENT_METHODS and method not in _COMMUNITY_METHODS and method not in _TEMPORAL_METHODS:
            if self.on_unbound == "abstain":
                return []
            raise UnknownRetrievalMethodError(
                f"retrieval method {method!r} is not served by this router; refusing to answer it from the document retriever")
        return self.single_hop.search(query, k, method)

    def index(self, path: str) -> dict:
        a = self.single_hop.index(path) if hasattr(self.single_hop, "index") else {}
        b = self.graph.index(path) if hasattr(self.graph, "index") else {}
        out = {"single_hop": a, "graph": b}
        for name, r in (("community", self.community), ("temporal", self.temporal),
                        ("analytical", self.analytical), ("multimodal", self.multimodal),
                        ("property_graph", self.property_graph), ("graph_closure", self.graph_closure)):
            if r is not None and hasattr(r, "index"):
                out[name] = r.index(path)
        return out

    @property
    def natural_query_methods(self) -> frozenset:
        """Methods whose bound retriever wants the user's own words (text-to-SQL), not the plan-cache key."""
        out = frozenset(getattr(self.analytical, "natural_query_methods", frozenset())) if self.analytical is not None else frozenset()
        if self.graph_closure is not None:
            out |= frozenset(getattr(self.graph_closure, "natural_query_methods", frozenset()))
        return out

    @property
    def typed_resolver(self):
        """The bound analytical provider when it can resolve typed operations (the runtime's deterministic fast path), else None."""
        a = self.analytical
        return a if a is not None and hasattr(a, "resolve") and hasattr(a, "execute") else None

    def method_capabilities(self, method: str) -> frozenset:
        """What the retriever bound to ``method`` declares ("exact", ...). An unbound analytical/multimodal method has none."""
        if method in _ANALYTICAL_METHODS:
            r = self.analytical
        elif method in _MULTIMODAL_METHODS:
            r = self.multimodal
        elif method in _TEMPORAL_METHODS:
            r = self.temporal
        elif method in _GRAPH_CLOSURE_METHODS:
            r = self.graph_closure
        elif method in _PROPERTY_GRAPH_METHODS:
            r = self.property_graph if self.is_bound(method) else None
        else:
            r = None
        if r is None or not hasattr(r, "info"):
            return frozenset()
        method_names = (_ANALYTICAL_METHODS | _MULTIMODAL_METHODS | _TEMPORAL_METHODS | _PROPERTY_GRAPH_METHODS
                        | _GRAPH_CLOSURE_METHODS)
        return frozenset(c for c in r.info().capabilities if c not in method_names)

    def info(self) -> PluginInfo:
        caps = set()
        for r in (self.single_hop, self.graph, self.community, self.temporal,
                  self.analytical, self.multimodal, self.property_graph, self.graph_closure):
            if r is not None and hasattr(r, "info"):
                caps |= set(r.info().capabilities)
        return PluginInfo(name="hop_router", kind="retriever", capabilities=frozenset(caps))
