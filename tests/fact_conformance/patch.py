"""The patch form of the pack: a case is a base response plus a list of operations, so the JSON stays small and any
language applies it in a few lines.

An operation is ``{"op": "replace" | "remove" | "add", "path": [<key or index>, ...], "value": <json>}``. ``path`` is a list
(not a JSON Pointer string) so keys need no escaping. ``replace`` sets the member at ``path`` (it must exist), ``remove``
deletes it, ``add`` sets a dict member or inserts into a list at the index (``-1`` appends). Operations apply in order.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List


def apply(base: Any, ops: List[Dict[str, Any]]) -> Any:
    doc = copy.deepcopy(base)
    for op in ops:
        path = op["path"]
        if not path:
            if op["op"] != "replace":
                raise ValueError("only replace applies to the root")
            doc = copy.deepcopy(op["value"])
            continue
        parent = doc
        for k in path[:-1]:
            parent = parent[k]
        last = path[-1]
        if op["op"] == "replace":
            if isinstance(parent, list):
                parent[last] = copy.deepcopy(op["value"])
            else:
                if last not in parent:
                    raise KeyError(f"replace of a missing member {path!r}")
                parent[last] = copy.deepcopy(op["value"])
        elif op["op"] == "remove":
            del parent[last]
        elif op["op"] == "add":
            if isinstance(parent, list):
                parent.insert(len(parent) if last == -1 else last, copy.deepcopy(op["value"]))
            else:
                parent[last] = copy.deepcopy(op["value"])
        else:
            raise ValueError(f"unknown op {op['op']!r}")
    return doc


def _same(a: Any, b: Any) -> bool:
    """Strict JSON equality (``1`` is not ``true``, ``1.0`` is not ``1``)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def diff(a: Any, b: Any, path: List[Any] = None) -> List[Dict[str, Any]]:
    """Operations that turn ``a`` into ``b`` (dict members and equal-length lists recursively; anything else replaced)."""
    path = path or []
    if type(a) is type(b) and isinstance(a, dict):
        ops: List[Dict[str, Any]] = []
        for k in a:
            if k not in b:
                ops.append({"op": "remove", "path": path + [k]})
            elif not _same(a[k], b[k]):
                ops.extend(diff(a[k], b[k], path + [k]))
        for k in b:
            if k not in a:
                ops.append({"op": "add", "path": path + [k], "value": copy.deepcopy(b[k])})
        return ops
    if type(a) is type(b) and isinstance(a, list) and len(a) == len(b):
        ops = []
        for i, (x, y) in enumerate(zip(a, b)):
            if not _same(x, y):
                ops.extend(diff(x, y, path + [i]))
        return ops
    if _same(a, b):
        return []
    return [{"op": "replace", "path": path, "value": copy.deepcopy(b)}]


__all__ = ["apply", "diff"]
