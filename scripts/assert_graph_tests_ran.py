"""Fail unless the graph test run EXECUTED: no skips, no failures, at least ``floor`` tests.

Usage: python scripts/assert_graph_tests_ran.py JUNIT_XML FLOOR [TEST_FILE ...]

With test files given, only the test cases of those files count (the report of a whole-suite run is read, so the graph tests
need not run a second time); without, every test case of the report counts. Prints the real counts so the CI log carries them.
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import PurePosixPath


def _module(path: str) -> str:
    """``tests/test_x.py`` -> ``tests.test_x`` (the JUnit ``classname`` prefix pytest writes for that file)."""
    p = PurePosixPath(path.replace("\\", "/"))
    return ".".join(p.with_suffix("").parts)


def main(path: str, floor: int, files: list[str]) -> int:
    root = ET.parse(path).getroot()
    modules = {_module(f) for f in files}
    tests = skipped = failed = 0
    for case in root.iter("testcase"):
        cls = case.get("classname", "")
        if modules and not any(cls == m or cls.startswith(m + ".") for m in modules):
            continue
        tests += 1
        if case.find("skipped") is not None:
            skipped += 1
        elif case.find("failure") is not None or case.find("error") is not None:
            failed += 1
    passed = tests - skipped - failed
    print(f"graph tests: {tests} collected, {passed} passed, {skipped} skipped, {failed} failed (floor {floor})")
    if skipped or failed or passed < floor:
        print("FAIL: the graph tests must all execute and pass; a skipped test is not qualification", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3:]))
