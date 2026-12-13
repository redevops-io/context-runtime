"""The narrow /memory/* routes: a thin HTTP pass-through to TemporalStore, for an external
consumer (e.g. DeerFlow) that should never need to import this package directly."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from context_runtime.control_plane import app as A
from context_runtime.control_plane import memory_store

KEY = "memory-test-control-plane-key"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTEXT_RUNTIME_API_KEY", KEY)
    monkeypatch.setenv("CONTEXT_RUNTIME_HOME", str(tmp_path))
    memory_store.reset_for_tests()
    with TestClient(A.app) as c:
        yield c
    memory_store.reset_for_tests()


def _h(key: str | None = KEY) -> dict:
    return {"X-API-Key": key} if key else {}


def test_write_requires_admin_key(client):
    body = {"namespace": "t1", "subject": "svc", "predicate": "owned_by", "object": "team-a"}
    assert client.post("/memory/fact", json=body).status_code == 401
    r = client.post("/memory/fact", json=body, headers=_h())
    assert r.status_code == 200
    assert r.json() == {"subject": "svc", "predicate": "owned_by", "object": "team-a",
                        "valid_from": "", "valid_to": None, "recorded_at": "", "meta": {}}


def test_write_then_read_roundtrip_with_provenance(client):
    body = {"namespace": "t1", "subject": "svc", "predicate": "owned_by", "object": "team-a",
            "valid_from": "2026-01-01", "recorded_at": "2026-01-01",
            "meta": {"source": "slack-export", "confidence": 0.9}}
    client.post("/memory/fact", json=body, headers=_h())
    r = client.get("/memory/fact", params={"namespace": "t1", "query": "svc owned"}, headers=_h())
    assert r.status_code == 200
    hits = r.json()
    assert len(hits) == 1
    assert hits[0]["meta"]["subject"] == "svc"
    assert hits[0]["meta"]["source"] == "slack-export"   # provenance survives the round trip
    assert hits[0]["meta"]["confidence"] == 0.9


def test_as_of_point_in_time_query(client):
    ns = "t2"
    client.post("/memory/fact", json={"namespace": ns, "subject": "svc", "predicate": "owner",
                                       "object": "alice", "valid_from": "2026-01-01",
                                       "valid_to": "2026-06-01"}, headers=_h())
    client.post("/memory/fact", json={"namespace": ns, "subject": "svc", "predicate": "owner",
                                       "object": "bob", "valid_from": "2026-06-01"}, headers=_h())
    before = client.get("/memory/fact", params={"namespace": ns, "query": "svc owner", "at": "2026-03-01"}, headers=_h()).json()
    after = client.get("/memory/fact", params={"namespace": ns, "query": "svc owner", "at": "2026-07-01"}, headers=_h()).json()
    assert before[0]["meta"]["object"] == "alice"
    assert after[0]["meta"]["object"] == "bob"


def test_changes_since_until(client):
    ns = "t3"
    client.post("/memory/fact", json={"namespace": ns, "subject": "svc", "predicate": "status",
                                       "object": "degraded", "valid_from": "2026-02-01"}, headers=_h())
    changes = client.get("/memory/changes", params={"namespace": ns, "since": "2026-01-01",
                                                      "until": "2026-03-01"}, headers=_h()).json()
    assert any(c.get("subject") == "svc" for c in changes)


def test_namespaces_are_isolated(client):
    client.post("/memory/fact", json={"namespace": "ns-a", "subject": "x", "predicate": "y",
                                       "object": "z"}, headers=_h())
    r = client.get("/memory/fact", params={"namespace": "ns-b", "query": "x y"}, headers=_h())
    assert r.json() == []


def test_persists_across_process_cache_reset(client, tmp_path):
    client.post("/memory/fact", json={"namespace": "durable", "subject": "svc", "predicate": "owner",
                                       "object": "carol"}, headers=_h())
    memory_store.reset_for_tests()   # drops the in-process cache; disk file remains
    r = client.get("/memory/fact", params={"namespace": "durable", "query": "svc owner"}, headers=_h())
    assert r.json()[0]["meta"]["object"] == "carol"


# ── tenant keys and the fact store ─────────────────────────────────────────────────────────────────────────────────────
# The fact store's namespaces are free-form names chosen by the writer (the control-plane key only), with no relation to a
# corpus tenant, and they are not even kept apart reliably on disk (``_fact_path`` drops every character but letters,
# digits, '-' and '_', so "a.b" and "ab" share a file). A tenant key therefore cannot be scoped to some namespaces: it is
# refused on every /memory route, including a namespace named like its own tenant. The control-plane key is unchanged.
TENANT_A, TENANT_B = "tenant-a", "tenant-b"
TENANT_KEY_A = "memory-test-tenant-key-a"


@pytest.fixture
def tenanted(client, monkeypatch):
    monkeypatch.setenv("CR_TENANT_KEYS", f"{TENANT_KEY_A}={TENANT_A};memory-test-tenant-key-star=*")
    for ns in (TENANT_A, TENANT_B, "default", f"{TENANT_A}-private", "tenant.a"):
        assert client.post("/memory/fact", json={"namespace": ns, "subject": "svc", "predicate": "owner",
                                                 "object": f"secret-of-{ns}"}, headers=_h()).status_code == 200
    return client


@pytest.mark.parametrize("cred", [TENANT_KEY_A, "memory-test-tenant-key-star"])
@pytest.mark.parametrize("path", ["/memory/fact", "/memory/changes"])
@pytest.mark.parametrize("query", [{}, {"namespace": TENANT_A}, {"namespace": TENANT_B}, {"namespace": "default"},
                                   {"namespace": "*"}, {"namespace": ""}, {"namespace": f"{TENANT_A}-private"},
                                   {"namespace": "tenant.a"}, {"namespace": f"{TENANT_A}/../{TENANT_B}"},
                                   {"namespace": [TENANT_A, TENANT_B]}, {"namespace": [TENANT_B, TENANT_A]}])
def test_a_tenant_key_reads_no_memory_namespace(tenanted, cred, path, query):
    for headers in ({"X-API-Key": cred}, {"Authorization": f"Bearer {cred}"}):
        r = tenanted.get(path, params={**query, "query": "svc owner"}, headers=headers)
        assert r.status_code == 401, (path, query, r.status_code)
        assert "secret-of" not in r.text


@pytest.mark.parametrize("path", ["/memory/fact/", "//memory/fact", "/memory//fact", "/MEMORY/fact", "/memory/fact%2f",
                                  "/memory/changes/", "/memory/./fact", "/memory/fact;x"])
def test_path_variants_do_not_open_the_fact_store_to_a_tenant_key(tenanted, path):
    r = tenanted.get(path, params={"namespace": TENANT_A, "query": "svc owner"}, headers={"X-API-Key": TENANT_KEY_A})
    assert r.status_code in (401, 404, 405, 307), r.status_code
    assert "secret-of" not in r.text


def test_an_unbound_credential_and_anonymous_tenant_mode_do_not_open_it(tenanted, monkeypatch):
    monkeypatch.setenv("CR_ALLOW_ANONYMOUS_TENANTS", "1")
    for headers in ({}, {"X-API-Key": "not-a-configured-key"}, {"X-API-Key": TENANT_KEY_A}):
        for path in ("/memory/fact", "/memory/changes"):
            assert tenanted.get(path, params={"namespace": TENANT_A}, headers=headers).status_code == 401


def test_the_control_plane_key_reads_every_namespace_as_before(tenanted):
    for ns in (TENANT_A, TENANT_B, "default"):
        for headers in (_h(), {"Authorization": f"Bearer {KEY}"}):
            hits = tenanted.get("/memory/fact", params={"namespace": ns, "query": "svc owner"}, headers=headers).json()
            assert [h["meta"]["object"] for h in hits] == [f"secret-of-{ns}"]
            changes = tenanted.get("/memory/changes", params={"namespace": ns, "since": "", "until": ""}, headers=headers)
            assert changes.status_code == 200
