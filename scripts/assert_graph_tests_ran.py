"""Fail unless the graph test run EXECUTED: no skips, no failures, at least ``floor`` tests.

Usage: python scripts/assert_graph_tests_ran.py JUNIT_XML FLOOR
Prints the real counts so the CI log carries them.
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET


def main(path: str, floor: int) -> int:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tests = sum(int(s.get("tests", 0)) for s in suites)
    skipped = sum(int(s.get("skipped", 0)) for s in suites)
    failed = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites)
    passed = tests - skipped - failed
    print(f"graph tests: {tests} collected, {passed} passed, {skipped} skipped, {failed} failed (floor {floor})")
    if skipped or failed or passed < floor:
        print("FAIL: the graph tests must all execute and pass; a skipped test is not qualification", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
