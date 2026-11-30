"""How the graph test modules ask for the optional ``graph`` extra (runtime_contracts.graph) and duckdb.

Locally and in a plain install they SKIP when the extra is absent. In CI the workflow installs runtime-contracts at a pinned revision and sets
``CR_REQUIRE_GRAPH_TESTS=1``: then a missing module is an error, never a skip - a skipped test is not qualification.
"""
from __future__ import annotations

import importlib
import os

import pytest


def required() -> bool:
    return os.environ.get("CR_REQUIRE_GRAPH_TESTS") == "1"


def require(module: str):
    if required():
        return importlib.import_module(module)          # ImportError is a collection error: the run fails
    return pytest.importorskip(module)
