"""FastAPI control plane — deploy, observe, and approve, from one place.

    uvicorn context_runtime.control_plane.app:app --port 8080
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import asdict
from pathlib import Path

import httpx
import yaml
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..adapters.store_temporal import TemporalFact
from ..platform_services import config_file, ensure_private_dir, state_dir
from . import channels, memory_store, views
from .context import Context
from .fleet import Fleet
from .registry import Module, Registry
from .router import Router
from .security import (
    Access,
    CorpusError,
    UnsafePath,
    allowed_tenants,
    authorize,
    credential_from_headers,
    env_flag,
    may_learn,
    parse_tenant_keys,
    resolve_corpus_dir,
    upstream_api_url,
)

CONFIG_PATH = str(config_file())


def require_api_key(request: Request) -> None:
    """Admin dependency, kept on the mutating routes as a second check behind the access gate.

    Fails closed: with neither ``CONTEXT_RUNTIME_API_KEY`` nor ``AGENTIC_OS_API_KEY`` set the
    answer is 503 (no access to protected operations without configured authentication); with a
    key set, a missing or wrong ``X-API-Key`` (or ``Authorization: Bearer``) is 401.
    """
    denied = authorize(Access.ADMIN, credential_from_headers(request.headers))
    if denied is not None:
        raise HTTPException(*denied)


# ───────────────────────────── access classification ─────────────────────────────
# Every route has exactly one access class. The AccessGate middleware below looks the matched
# route up in this table before any handler runs; a route that is not listed is refused (fail
# closed), and tests/test_control_plane_access.py compares the live route table with its own
# copy of this one, so a new route cannot ship open by accident.
#
#   PUBLIC  no credential. Only GET /health, which answers {"status": "ok"} and nothing else.
#   READER  the control-plane key or a tenant key from CR_TENANT_KEYS (tenant-scoped reads and chat). A request changes
#           learned state only when its credential may learn (security.may_learn: the control-plane key, or a key listed
#           in CR_LEARNING_KEYS); for any other credential the request runs as if learning were frozen.
#   ADMIN   the control-plane key (CONTEXT_RUNTIME_API_KEY / AGENTIC_OS_API_KEY) only.
#
# With the credential a class needs not configured on the server, every caller gets 503.
ACCESS: dict[tuple[str, str], Access] = {
    ("GET", "/health"): Access.PUBLIC,
    # dashboards and fleet information
    ("GET", "/"): Access.ADMIN,
    ("GET", "/overview"): Access.ADMIN,
    ("GET", "/modules"): Access.ADMIN,
    ("GET", "/status"): Access.ADMIN,
    ("GET", "/api/fleet"): Access.ADMIN,
    ("GET", "/notify/status"): Access.ADMIN,
    ("GET", "/learning/status"): Access.ADMIN,
    ("GET", "/m/{name}"): Access.ADMIN,
    ("GET", "/m/{name}/raw"): Access.ADMIN,
    ("GET", "/m/{name}/api/{path:path}"): Access.ADMIN,
    ("POST", "/m/{name}/api/{path:path}"): Access.ADMIN,
    ("*", "/assets"): Access.ADMIN,
    # control plane: lifecycle, approvals, jobs, agents, policy
    ("POST", "/up"): Access.ADMIN,
    ("POST", "/down"): Access.ADMIN,
    ("GET", "/approvals"): Access.ADMIN,
    ("POST", "/approvals/{approval_id}/{decision}"): Access.ADMIN,
    ("POST", "/dispatch"): Access.ADMIN,
    ("GET", "/jobs/{job_id}"): Access.ADMIN,
    # narrow memory service (bi-temporal fact store, for an external consumer over HTTP)
    # The fact store's namespaces are free-form names chosen by whoever writes, with no relation to a corpus tenant, so a
    # tenant key cannot be scoped to some of them: reading is for the control-plane key only, like writing.
    ("POST", "/memory/fact"): Access.ADMIN,
    ("GET", "/memory/fact"): Access.ADMIN,
    ("GET", "/memory/changes"): Access.ADMIN,
    ("POST", "/agent/run"): Access.ADMIN,
    ("POST", "/agent/outcome"): Access.ADMIN,
    ("GET", "/agent/policy/{module}"): Access.ADMIN,
    # video-generation planning
    ("GET", "/vibex/criteria"): Access.ADMIN,
    ("POST", "/vibex/scenario"): Access.ADMIN,
    ("POST", "/vibex/plan"): Access.ADMIN,
    ("POST", "/vibex/score"): Access.ADMIN,
    ("GET", "/vibex/scoreboard"): Access.ADMIN,
    # retrieval tenants: administration and learning
    ("POST", "/librechat/ingest"): Access.ADMIN,
    ("POST", "/librechat/judge"): Access.ADMIN,
    ("POST", "/librechat/feedback"): Access.ADMIN,
    ("POST", "/librechat/chat"): Access.ADMIN,
    # retrieval tenants: reads and chat (control-plane key, or a tenant key bound to the tenant)
    ("POST", "/librechat/retrieve"): Access.READER,
    ("POST", "/librechat/compare"): Access.READER,
    ("POST", "/librechat/explain"): Access.READER,
    ("GET", "/librechat/image"): Access.READER,
    ("GET", "/librechat/policy"): Access.READER,
    ("GET", "/v1/models"): Access.READER,
    ("POST", "/v1/chat/completions"): Access.READER,
}
_ACCESS_ORDER = {Access.PUBLIC: 0, Access.READER: 1, Access.ADMIN: 2}


def route_access(method: str, path: str) -> Access | None:
    """The access class of a route template, or None when it is not classified. A method that is
    not listed for a known path (HEAD, a 405) gets the strictest class listed for that path."""
    exact = ACCESS.get((method, path)) or ACCESS.get(("*", path))
    if exact is not None:
        return exact
    same_path = [a for (_, p), a in ACCESS.items() if p == path]
    return max(same_path, key=_ACCESS_ORDER.__getitem__) if same_path else None


class AccessGate:
    """Pure-ASGI gate in front of every route (mounts, documentation routes and all methods
    included): classify the matched route, authorize the credential, and only then call the app.
    Requests that match no route fall through to the 404 of the router."""

    def __init__(self, asgi_app, fastapi_app) -> None:
        self.app = asgi_app
        self.fastapi_app = fastapi_app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from starlette.responses import JSONResponse
        from starlette.routing import Match
        matched = None
        for route in self.fastapi_app.router.routes:
            match, _ = route.matches(scope)
            if match is Match.FULL:
                matched = route
                break
            if match is Match.PARTIAL and matched is None:
                matched = route
        if matched is None:
            await self.app(scope, receive, send)
            return
        access = route_access(scope["method"], matched.path)
        if access is None:
            denied = (503, "route is not classified")
        else:
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            denied = authorize(access, credential_from_headers(headers))
        if denied is not None:
            await JSONResponse({"detail": denied[1]}, status_code=denied[0])(scope, receive, send)
            return
        # Learning is authorized by the credential, not only by the learning switches: a read-only caller's request runs
        # as if learning were frozen, including the learning it queues (see _submit_learn).
        # The service's own learning mode is applied here too, explicitly (_learning_mode: unset means frozen).
        from ..integrations.bandit import request_learning
        with request_learning(access is not None and may_learn(credential_from_headers(headers))
                              and not _learning_mode()[0]):
            await self.app(scope, receive, send)


def _build() -> Fleet:
    registry = Registry.load()
    cfg = {}
    if Path(CONFIG_PATH).exists():
        cfg = yaml.safe_load(Path(CONFIG_PATH).read_text(encoding="utf-8")) or {}
    router = Router.from_config(cfg.get("router", {"tiers": []}))
    # Hermes 0.17 chat notifier — no-op until a Telegram/Slack token is configured.
    notifier = channels.Notifier()
    home = ensure_private_dir(state_dir())
    ctx = Context(home, notifier=notifier)
    return Fleet(registry, router, ctx, home=home)   # learned policies persist under home (/data)


# The generated documentation routes (/docs, /redoc, /openapi.json) would publish the route
# inventory to anyone who can reach the port, so they are not served.
app = FastAPI(title="Context Runtime control plane", version="0.1.0",
              docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(AccessGate, fastapi_app=app)   # added before CORS so CORS wraps the gate's answers

# CORS so the vibexgen web UI (a different origin) can call /vibex/* directly.
# Configurable via CR_CORS_ORIGINS (comma-separated); defaults to the vibexgen origins.
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

_cors = os.environ.get(
    "CR_CORS_ORIGINS",
    # vibexgen origins + LibreChat (the retrieval-comparison panel fetches /librechat/compare
    # from the browser at :3080, so its origin must be allowed or the panel silently hides).
    "https://vibexgen.io,https://www.vibexgen.io,http://localhost:5173,http://localhost:8080,"
    "http://localhost:3080,http://127.0.0.1:3080",
).split(",")
app.add_middleware(
    CORSMiddleware, allow_origins=[o.strip() for o in _cors if o.strip()],
    allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"],
)
# Building the fleet is the authorization gate: a privileged fleet that cannot name a plane to ask raises here,
# so the container exits instead of serving a dashboard over a fleet whose every call is denied. A fleet
# declared diagnostic (CR_EXECUTION_MODE=diagnostic, with a written reason) comes up and is built without an
# execution path — no tenants, so /up, /dispatch and /agent/run have nothing to fall back to.
_FROZEN_POLICIES = ("learned", "default")
_LEARNING_ON = ("0", "false", "off")
_FROZEN_VALUES = ("1", "true", "yes", "on")


def _learning_mode() -> tuple[bool, str]:
    """(frozen, why) for this service. It learns only when CR_LEARNING_FROZEN is explicitly 0, false or off; unset, or a
    value it does not recognise, means frozen: a missing or mistyped setting fails closed. The service passes this to every
    learner it builds and every request it serves instead of relying on the library's permissive default."""
    raw = os.environ.get("CR_LEARNING_FROZEN")
    value = (raw or "").strip().lower()
    if not value:
        return True, "CR_LEARNING_FROZEN unset -> frozen (fail-closed)"
    if value in _LEARNING_ON:
        return False, f"CR_LEARNING_FROZEN={value} -> learning"
    if value in _FROZEN_VALUES:
        return True, f"CR_LEARNING_FROZEN={value} -> frozen"
    return True, f"CR_LEARNING_FROZEN={raw!r} is not recognised -> frozen (fail-closed)"


def _frozen_serves_default() -> bool:
    """True while learning is frozen and the fixed default decides: no learned file is read or written (see the learning
    modes further down, and docs/chat-demo-learning-modes.md). CR_FROZEN_POLICY unset means `default`: a missing setting
    fails closed. Serving learned state while frozen is an explicit `CR_FROZEN_POLICY=learned`."""
    policy = os.getenv("CR_FROZEN_POLICY", "").strip().lower() or "default"
    if policy not in _FROZEN_POLICIES:
        raise RuntimeError(f"CR_FROZEN_POLICY must be one of {', '.join(_FROZEN_POLICIES)}, not {policy!r}")
    return _learning_mode()[0] and policy == "default"


def _log_learning_mode() -> None:
    import logging
    frozen, why = _learning_mode()
    logging.getLogger("context_runtime.learning").warning("learning mode: %s (%s)", "frozen" if frozen else "learning", why)


fleet = _build()
# The learning mode is decided before any tenant is stood up: the module tenants read (or do not read) their learned files
# when they are built, so it must be set on the fleet first.
_log_learning_mode()   # once, at start-up
fleet.learned_state = not _frozen_serves_default()
fleet.require_approved_state = True   # a module tenant loads only an approved learned-state file of its scope
fleet.learning_frozen = _learning_mode()[0]
if fleet.privileged:
    fleet.up()  # (b) stand up every module as a Context Runtime tenant → deployed
# Hermes 0.17 inbound chatops gateway — daemon thread, started only if a channel
# is configured (closed by default; honors AGENTIC_OS_GATEWAY_ALLOW / _OPEN).
_gateway = channels.Gateway(fleet)


@app.on_event("startup")
def _start_gateway() -> None:
    _gateway.start()

# Serve the per-repo card images (deploy/assets/repos/<name>.png) at /assets/...
_ASSETS_DIR = Path(__file__).resolve().parent.parent / "deploy" / "assets"
if _ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")

# Functional grouping of modules for the dashboard (order matters).
GROUPS: dict[str, list[str]] = {
    "Money": ["agentic-billing", "agentic-books"],
    "Customers": ["agentic-support", "social-autopilot"],
    "Security & Compliance": ["edge-sentinel", "agentic-compliance"],
    "Growth & Intelligence": ["control-tower", "market-radar", "growth-engine", "outreach-engine"],
    "Build & Platform": ["sidekick"],
}


def _group_for(name: str) -> str:
    for group, members in GROUPS.items():
        if name in members:
            return group
    return "Other"


# Cross-module workflows (mirrors WORKFLOWS in DASHBOARD_HTML) — shown on /overview.
WORKFLOWS: list[dict] = [
    {"name": "New customer onboarding",
     "desc": "Set up the subscription, send a welcome + onboarding, record the books entry, and file the consent record.",
     "steps": ["agentic-billing", "agentic-support", "agentic-books", "agentic-compliance"]},
    {"name": "Storm-damage lead → booked job",
     "desc": "Spot the demand spike, put spend where it converts, answer the lead, and bill the booked job.",
     "steps": ["market-radar", "growth-engine", "agentic-support", "agentic-billing"]},
    {"name": "Security incident",
     "desc": "Triage the threat and propose a block, then log the audit-ready compliance evidence.",
     "steps": ["edge-sentinel", "agentic-compliance"]},
]

# Static module → OSS core label (the live ✓/✕ still comes from each /health).
MODULE_CORES: dict[str, str] = {
    "agentic-billing": "Lago", "agentic-books": "ERPNext", "agentic-compliance": "OpenSCAP",
    "control-tower": "Metabase", "edge-sentinel": "CrowdSec", "market-radar": "changedetection",
    "growth-engine": "Umami", "social-autopilot": "Postiz", "agentic-support": "Chatwoot",
    "outreach-engine": "Twenty CRM",
}


# --- real agent-service wiring ----------------------------------------------
# Map each catalog module (modules.yaml name) to the REAL agentic-module service
# running in the integrated compose. Service names are the agent dir names
# (billing, support, …) on internal ports 8201-8209; the control plane proxies
# /m/<name> here and health-checks /health here. Modules NOT in this map have no
# real agent yet (sidekick -> tool/source-only) and keep their existing behavior.
# agentic-books -> http://books:8209 wraps the real ERPNext core.
MODULE_SERVICES: dict[str, str] = {
    "agentic-billing": "http://billing:8201",
    "control-tower": "http://control-tower:8202",
    "edge-sentinel": "http://edge-sentinel:8203",
    "market-radar": "http://market-radar:8204",
    "growth-engine": "http://growth-engine:8205",
    "social-autopilot": "http://social-autopilot:8206",
    "agentic-support": "http://support:8207",
    "agentic-compliance": "http://compliance:8208",
    "agentic-books": "http://books:8209",
    "agentic-crm": "http://agentic-crm:8210",
    "lifecycle": "http://lifecycle:8211",
    "agentic-privacy": "http://agentic-privacy:8212",
    "growth-assistant": "http://growth-assistant:8213",
    "outreach-engine": "http://outreach-engine:8214",
}

# Allow overriding the whole map (or single entries) via env, e.g.
#   MODULE_SERVICE_agentic_billing=http://billing:8201
for _name in list(MODULE_SERVICES):
    _override = os.environ.get("MODULE_SERVICE_" + _name.replace("-", "_"))
    if _override:
        MODULE_SERVICES[_name] = _override.rstrip("/")

# Short service-name aliases so /m/billing and /m/agentic-billing both resolve
# (the compose service / agent-dir name is the short one: billing, support, …).
SERVICE_ALIASES: dict[str, str] = {
    url.split("//", 1)[1].split(":", 1)[0]: name
    for name, url in MODULE_SERVICES.items()
}


def _resolve_module_name(name: str) -> str:
    """Map a short service alias (billing) to its catalog name (agentic-billing)."""
    return SERVICE_ALIASES.get(name, name)


def _has_real_agent(m: Module) -> bool:
    return m.name in MODULE_SERVICES


class ModuleList(BaseModel):
    name: str
    repo: str
    pain: str
    agents: list[str]


# --- live fleet aggregation --------------------------------------------------
async def _probe_health(client: httpx.AsyncClient, m: Module) -> dict:
    """Probe a module's REAL agent service /health. Never raises.

    Returns {"health","core","connected"}: ``health`` is the agent service reachability
    ("up"/"down"); ``core`` (e.g. "lago") and ``connected`` come straight from the agent's
    own /health JSON, so a card can show "core: Lago ✓". Modules without a real agent
    (agentic-books, sidekick) report health="n/a".
    """
    base = MODULE_SERVICES.get(m.name)
    if base is None:
        # No real agent yet: books -> coming soon / on EC2; sidekick -> tool.
        coming = "coming soon · on EC2" if m.deploy == "compose" else None
        return {"health": "n/a", "core": coming, "connected": None}
    try:
        resp = await client.get(f"{base}/health", timeout=2.5)
        up = 200 <= resp.status_code < 300
        body = {}
        try:
            body = resp.json()
        except Exception:
            body = {}
        return {
            "health": "up" if up else "down",
            "core": body.get("core"),
            "connected": body.get("connected"),
        }
    except Exception:
        return {"health": "down", "core": None, "connected": None}


@app.get("/api/fleet")
async def api_fleet() -> list[dict]:
    """Aggregate every module with a live health probe of its real agent service.

    Health checks run concurrently with a short timeout, so one slow or missing
    module can never block the response. ``core`` + ``connected`` are surfaced from
    each agent's /health so cards can show e.g. "core: Lago ✓".
    """
    mods = list(fleet.registry)
    async with httpx.AsyncClient() as client:
        probes = await asyncio.gather(*(_probe_health(client, m) for m in mods))
    return [
        {
            "name": m.name,
            "repo": m.repo,
            "pain": m.pain,
            "tagline": m.tagline,
            "agents": list(m.agents),
            "approval_required": list(m.approval_required),
            "deploy": m.deploy,
            "port": m.port,
            "health": p["health"],
            "core": p["core"],
            "connected": p["connected"],
            "has_agent": _has_real_agent(m),
            "group": _group_for(m.name),
        }
        for m, p in zip(mods, probes)
    ]


def _switcher_list() -> list[dict]:
    """Modules with a live dashboard, for the shell's jump-to-module dropdown."""
    return [
        {"name": m.name, "group": _group_for(m.name)}
        for m in fleet.registry
        if _has_real_agent(m)
    ]


def _module_meta() -> dict:
    """name -> {pain,tagline,core,repo,group} for the overview module map."""
    return {
        m.name: {
            "pain": m.pain, "tagline": m.tagline, "repo": m.repo,
            "core": MODULE_CORES.get(m.name), "group": _group_for(m.name),
        }
        for m in fleet.registry
    }


@app.get("/m/{name}/raw", response_class=HTMLResponse)
async def module_proxy_raw(name: str) -> HTMLResponse:
    """Reverse-proxy a module's REAL agent-service dashboard, same-origin on :8080.

    Proxies to the agent service's ``/`` (the live MD3 dashboard rendered from real
    OSS-core data). Agent pages are self-contained (inline CSS, no root-relative
    assets), so no URL rewriting is needed. This is the bare page; ``/m/<name>``
    wraps it in the nav shell (back / breadcrumb / switcher). Modules without a
    real agent (sidekick: deploy=tool) have no live dashboard.
    """
    name = _resolve_module_name(name)
    try:
        fleet.registry.get(name)
    except KeyError:
        raise HTTPException(404, f"no module {name}")
    base = MODULE_SERVICES.get(name)
    if base is None:
        raise HTTPException(404, f"module {name} has no live dashboard")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{base}/", timeout=8.0)
    except Exception:
        raise HTTPException(502, f"module {name} is not reachable")
    return HTMLResponse(content=resp.text, status_code=resp.status_code)


@app.api_route("/m/{name}/api/{path:path}", methods=["GET", "POST"])
async def module_api(name: str, path: str, request: Request) -> Response:
    """Forward /m/<name>/api/<path> to the module's /api/<path> (GET + POST).

    ONLY /api/* is forwarded — a module's powerful /agent/run lives OUTSIDE /api/
    and therefore stays private (never reachable through demo.redevops.io). This is
    the public surface for chat + read-only data. The real client IP is passed
    through (CF-Connecting-IP / X-Forwarded-For) so a module can rate-limit.
    """
    name = _resolve_module_name(name)
    base = MODULE_SERVICES.get(name)
    if base is None:
        raise HTTPException(404, f"no module {name}")
    try:
        upstream = upstream_api_url(base, path)
    except UnsafePath:
        raise HTTPException(400, "invalid path")
    client_ip = (request.headers.get("cf-connecting-ip")
                 or (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
                 or (request.client.host if request.client else ""))
    body = await request.body()
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.request(
                request.method, upstream,
                params=dict(request.query_params), content=body,
                headers={"content-type": request.headers.get("content-type", "application/json"),
                         "x-forwarded-for": client_ip},
                timeout=210.0)
    except Exception:
        raise HTTPException(502, f"module {name} api unreachable")
    return Response(content=resp.content, status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"))


@app.get("/m/{name}", response_class=HTMLResponse)
async def module_shell(name: str) -> HTMLResponse:
    """A module dashboard wrapped in persistent nav chrome.

    Fixes the dead-end problem: the proxied page (now at ``/m/<name>/raw``) renders
    in a same-origin iframe inside a top bar carrying back-to-OS, a breadcrumb, a
    live health dot, a jump-to-module switcher, and the source link.
    """
    name = _resolve_module_name(name)
    try:
        m = fleet.registry.get(name)
    except KeyError:
        raise HTTPException(404, f"no module {name}")
    if name not in MODULE_SERVICES:
        raise HTTPException(404, f"module {name} has no live dashboard")
    return HTMLResponse(views.module_shell(
        name=name, group=_group_for(name), repo=m.repo, switcher=_switcher_list(),
    ))


@app.get("/overview", response_class=HTMLResponse)
async def overview() -> HTMLResponse:
    """The 'how it works' page: kernel + grouped module map + cross-module workflows."""
    return HTMLResponse(views.overview_page(
        groups=GROUPS,
        has_agent=set(MODULE_SERVICES),
        module_meta=_module_meta(),
        workflows=WORKFLOWS,
    ))


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML


@app.get("/health")
def health() -> dict:
    """Liveness, plus the one fact that stops a deny-only instance being read as a working one.

    It used to answer ``{"status": "ok"}`` and nothing else, on the grounds that a public route should
    disclose nothing about the deployment. That held until the fleet could stand up with no authorization plane
    and keep answering this endpoint while every tool call came back denied — the dashboard's green tick was
    then indistinguishable from the outage it was supposed to detect. Two booleans are disclosed, both derived
    from this process's own start-up decision: no paths, no tenants, no configuration, no module names.
    """
    return {"status": "ok", "mode": "diagnostic" if not fleet.privileged else "execute",
            "privileged_execution": fleet.privileged}


def require_execution() -> None:
    """Refuse, before the handler runs, on the routes that would make a diagnostic instance execute.

    The handlers would fail anyway — there are no tenants — but a 500 from inside ``fleet.up()`` reads like a
    crash, and this state is not a crash: it is a deployment that said what it is. 503 says so, and says what
    to change.
    """
    if not fleet.privileged:
        raise HTTPException(503, "this control plane is running in the diagnostic mode (no authorization plane "
                                 "was installed, so privileged execution is not available in it). To run "
                                 "actions, start the execution instance: install a plane with "
                                 "context_runtime.tools.set_default_authorizer(...) before the control plane "
                                 "imports, or declare local authority with CR_LOCAL_AUTHORITY=\"why this "
                                 "process may act as the operator\".")


@app.get("/modules", response_model=list[ModuleList])
def modules() -> list[ModuleList]:
    return [ModuleList(name=m.name, repo=m.repo, pain=m.pain, agents=list(m.agents))
            for m in fleet.registry]


@app.get("/status")
def status() -> list[dict]:
    return [asdict(s) for s in fleet.status()]


@app.post("/up", dependencies=[Depends(require_api_key), Depends(require_execution)])
def up(names: list[str] | None = None) -> list[dict]:
    return [asdict(s) for s in fleet.up(*(names or []))]


@app.post("/down", dependencies=[Depends(require_api_key)])
def down(names: list[str] | None = None) -> list[dict]:
    return [asdict(s) for s in fleet.down(*(names or []))]


@app.get("/approvals")
def approvals() -> list[dict]:
    return [asdict(a) for a in fleet.context.pending()]


@app.post("/approvals/{approval_id}/{decision}", dependencies=[Depends(require_api_key)])
def resolve(approval_id: str, decision: str) -> dict:
    if decision not in ("approve", "reject"):
        raise HTTPException(400, "decision must be approve|reject")
    ap = fleet.context.resolve(approval_id, approved=decision == "approve")
    if ap is None:
        raise HTTPException(404, f"no pending approval {approval_id}")
    return asdict(ap)


class DispatchRequest(BaseModel):
    module: str
    agent: str
    action: str
    prompt: str = ""
    capability: str = "reason"
    background: bool = False


@app.post("/dispatch", dependencies=[Depends(require_api_key), Depends(require_execution)])
def dispatch(req: DispatchRequest) -> dict:
    """Run one agent action through the fleet (router-picked model).

    Approval-gated actions return a pending Approval (and ping chat if a notifier
    is configured); ``background=true`` returns a job handle immediately (Hermes
    0.17 background subagents) — poll ``/jobs/<id>``."""
    try:
        out = fleet.dispatch(req.module, req.agent, req.action, req.prompt,
                             capability=req.capability, background=req.background)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))
    if hasattr(out, "id"):          # an Approval
        return {"kind": "approval", **asdict(out)}
    if isinstance(out, dict) and "job_id" in out:   # a background job handle
        return {"kind": "job", **out}
    if isinstance(out, dict):                        # a Context Runtime plan result
        return out
    return {"kind": "result", "text": out}


@app.get("/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = fleet.job(job_id)
    if job is None:
        raise HTTPException(404, f"no job {job_id}")
    return {"job_id": job_id, **job}


class MemoryFactRequest(BaseModel):
    namespace: str = "default"
    subject: str
    predicate: str
    object: str
    valid_from: str = ""
    valid_to: str | None = None
    recorded_at: str = ""
    meta: dict = {}


@app.post("/memory/fact", dependencies=[Depends(require_api_key)])
def memory_write_fact(req: MemoryFactRequest) -> dict:
    """Write one provenance-tracked fact. A thin pass-through to ``TemporalStore.add`` — no fact
    semantics beyond what ``adapters/store_temporal.py`` already implements; this route and its
    two GET siblings below exist to let an external consumer (e.g. a DeerFlow deployment) reach
    the bi-temporal fact store over plain HTTP instead of importing this package directly."""
    store = memory_store.get_store(req.namespace)
    store.add(req.subject, req.predicate, req.object, valid_from=req.valid_from,
              valid_to=req.valid_to, recorded_at=req.recorded_at, meta=dict(req.meta))
    fact = TemporalFact(req.subject, req.predicate, req.object, req.valid_from, req.valid_to,
                         req.recorded_at, dict(req.meta))
    memory_store.append_fact(req.namespace, fact)
    return {"subject": fact.subject, "predicate": fact.predicate, "object": fact.obj,
            "valid_from": fact.valid_from, "valid_to": fact.valid_to,
            "recorded_at": fact.recorded_at, "meta": fact.meta}


@app.get("/memory/fact", dependencies=[Depends(require_api_key)])
def memory_read_fact(namespace: str = "default", query: str = "", k: int = 5,
                      at: str | None = None, known_at: str | None = None) -> list[dict]:
    """Point-in-time fact query. ``at`` omitted returns current (not-yet-superseded) facts;
    ``at``/``known_at`` set answers "what was true, as known at that time" — a thin pass-through
    to ``TemporalStore.search``/``as_of``."""
    store = memory_store.get_store(namespace)
    hits = store.search(query, k) if at is None else store.as_of(query, k, at=at, known_at=known_at)
    return [asdict(h) for h in hits]


@app.get("/memory/changes", dependencies=[Depends(require_api_key)])
def memory_changes(namespace: str = "default", query: str = "", since: str = "",
                    until: str = "", k: int = 20) -> list[dict]:
    """"What changed, and when?" — a thin pass-through to ``TemporalStore.changes``."""
    return memory_store.get_store(namespace).changes(query, since=since, until=until, k=k)


@app.get("/notify/status")
def notify_status() -> dict:
    """What chat channels are wired + whether the inbound gateway is running."""
    n = fleet.context.notifier
    chans = [c.name for c in n.channels] if n is not None else []
    return {"channels": chans, "notifier_enabled": bool(chans),
            "gateway_running": bool(_gateway.channels)}


# --- single-page dashboard ---------------------------------------------------
DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>redevops.io — Agentic Business OS · Summit Roofing Co.</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500&family=Roboto+Mono:wght@400;500&display=swap">
<style>
  :root{
    --surface-dim:#0e0e11; --surface:#131316; --surface-bright:#393a3d;
    --surface-container-lowest:#0d0e10; --surface-container-low:#1b1b1f;
    --surface-container:#1f1f23; --surface-container-high:#2a2a2e; --surface-container-highest:#353539;
    --on-surface:#e4e2e6; --on-surface-variant:#c7c5ca; --on-surface-muted:#918f96;
    --outline:#938f99; --outline-variant:#2f2f33;
    --primary:#4fd1c5; --on-primary:#00201c; --primary-container:#00504a; --on-primary-container:#a8f0e6;
    --secondary:#f5b544; --on-secondary:#3d2e00; --secondary-container:#5c4500;
    --success:#5bd98a; --success-container:#0f3d22; --warning:#f5b544; --warning-container:#4a3500;
    --danger:#f2544f; --danger-container:#5c1512; --info:#5aa9f0; --info-container:#103a5c;
    --sp-1:4px;--sp-2:8px;--sp-3:12px;--sp-4:16px;--sp-5:24px;--sp-6:32px;--sp-7:40px;--sp-8:48px;
    --radius-sm:8px;--radius-md:12px;--radius-lg:16px;--radius-xl:28px;--radius-pill:999px;
    --shadow-1:0 1px 2px rgba(0,0,0,.45);--shadow-2:0 2px 6px rgba(0,0,0,.5);
    --font-sans:"Roboto",system-ui,-apple-system,"Segoe UI",sans-serif;
    --font-mono:"Roboto Mono",ui-monospace,"SF Mono",monospace;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--surface);color:var(--on-surface);font-family:var(--font-sans);line-height:1.45;padding:var(--sp-5)}
  a{color:var(--primary);text-decoration:none}
  .shell{max-width:1440px;margin-inline:auto;display:flex;flex-direction:column;gap:var(--sp-5)}
  .grid{display:grid;gap:var(--sp-4)}
  .pill{display:inline-flex;align-items:center;gap:6px;height:24px;padding:0 10px;border-radius:var(--radius-pill);font:500 12px/1 var(--font-sans)}
  .pill--success{background:var(--success-container);color:var(--success)}
  .pill--warn{background:var(--warning-container);color:var(--warning)}
  .pill--danger{background:var(--danger-container);color:var(--danger)}
  .pill--neutral{background:var(--surface-container-highest);color:var(--on-surface-variant)}
  .pill__dot{width:6px;height:6px;border-radius:50%;background:currentColor}

  /* compact app bar */
  .appbar{background:var(--surface-container-low);border:1px solid var(--outline-variant);border-radius:var(--radius-lg);padding:var(--sp-5)}
  .appbar__row{display:flex;align-items:center;justify-content:space-between;gap:var(--sp-4);flex-wrap:wrap}
  .appbar h1{margin:0;font:400 24px/32px var(--font-sans);color:var(--on-surface)}
  .appbar h1 .accent{color:var(--primary)}
  .appbar__sub{margin-top:var(--sp-1);color:var(--on-surface-muted);font:400 14px/20px var(--font-sans)}
  .appbar__tenant{margin-top:var(--sp-2);color:var(--on-surface-variant);font:400 13px/18px var(--font-sans)}
  .appbar__tenant b{color:var(--on-surface)}
  .fleet-pill{font:500 13px/1 var(--font-mono);font-feature-settings:"tnum"}

  /* slim two-card band */
  .band{display:grid;gap:var(--sp-4);grid-template-columns:1fr 1fr}
  @media(max-width:839px){.band{grid-template-columns:1fr}}
  .card{background:var(--surface-container);border:1px solid var(--outline-variant);border-radius:var(--radius-lg);padding:var(--sp-5);display:flex;flex-direction:column;gap:var(--sp-3)}
  .card__title{margin:0;font:500 12px/16px var(--font-sans);letter-spacing:.5px;text-transform:uppercase;color:var(--on-surface-muted)}
  .card ul{margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:var(--sp-3)}
  .card li{font:400 14px/20px var(--font-sans);color:var(--on-surface)}
  .meta{color:var(--on-surface-muted);font:400 12px/16px var(--font-mono)}
  .wf-name{color:var(--primary);font:500 14px/20px var(--font-sans)}
  .wf-steps{color:var(--on-surface-muted);font:400 12px/16px var(--font-sans)}
  .empty{color:var(--on-surface-muted);font:400 14px/20px var(--font-sans)}

  /* functional groups */
  .group{display:flex;flex-direction:column;gap:var(--sp-4)}
  .group-label{font:500 12px/16px var(--font-sans);letter-spacing:.5px;text-transform:uppercase;color:var(--primary);display:flex;align-items:center;gap:var(--sp-3);margin:0}
  .group-label::after{content:"";flex:1;height:1px;background:var(--outline-variant)}
  .module-grid{display:grid;gap:var(--sp-4);grid-template-columns:repeat(auto-fit,minmax(320px,1fr));align-items:stretch}

  /* equal-height module cards */
  .mcard{background:var(--surface-container);border:1px solid var(--outline-variant);border-radius:var(--radius-lg);
    display:flex;flex-direction:column;overflow:hidden;transition:border-color .15s,background .15s}
  .mcard:hover{border-color:var(--primary);background:var(--surface-container-high)}
  .mcard .thumb{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;background:var(--surface-container-high);border-bottom:1px solid var(--outline-variant)}
  .mcard .body{padding:var(--sp-4) var(--sp-5);display:flex;flex-direction:column;gap:var(--sp-3);flex:1}
  .mcard .top{display:flex;align-items:center;justify-content:space-between;gap:var(--sp-3)}
  .mcard .name{font:500 16px/24px var(--font-sans);letter-spacing:.15px;color:var(--on-surface)}
  .mcard .pain{align-self:flex-start;font:500 12px/16px var(--font-sans);letter-spacing:.5px;text-transform:uppercase;
    color:var(--primary);background:var(--primary-container);color:var(--on-primary-container);padding:2px 10px;border-radius:var(--radius-pill)}
  .mcard .tagline{color:var(--on-surface-variant);font:400 14px/20px var(--font-sans)}
  .chips{display:flex;flex-wrap:wrap;gap:var(--sp-2)}
  .chip{font:400 12px/16px var(--font-sans);color:var(--on-surface-variant);background:var(--surface-container-high);
    border:1px solid var(--outline-variant);padding:2px 8px;border-radius:var(--radius-sm)}
  .approval-note{align-self:flex-start;font:400 12px/16px var(--font-sans);color:var(--warning);
    background:var(--warning-container);border-radius:var(--radius-sm);padding:4px 10px}
  .status{display:flex;align-items:center;gap:var(--sp-2);font:400 13px/18px var(--font-sans);color:var(--on-surface-muted)}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--on-surface-muted);flex:none}
  .dot.up{background:var(--success);box-shadow:0 0 8px rgba(91,217,138,.7)}
  .dot.down{background:var(--danger)}
  .dot.na{background:var(--on-surface-muted)}
  .mcard .foot{margin-top:auto;padding:var(--sp-4) var(--sp-5);border-top:1px solid var(--outline-variant);
    display:flex;align-items:center;gap:var(--sp-4)}
  .btn-open{font:500 14px/1 var(--font-sans);color:var(--on-primary);background:var(--primary);
    padding:9px 16px;border-radius:var(--radius-pill)}
  .btn-open:hover{background:var(--primary-container);color:var(--on-primary-container)}
  .src{font:400 13px/18px var(--font-sans);color:var(--on-surface-muted)}
  .src:hover{color:var(--primary)}
  .tool-note{font:400 13px/18px var(--font-sans);color:var(--secondary)}
  .demo-note{display:flex;align-items:center;gap:var(--sp-3);background:var(--info-container);
    color:var(--info);border:1px solid var(--outline-variant);border-radius:var(--radius-lg);
    padding:10px var(--sp-5);font:400 13px/18px var(--font-sans)}
  .demo-note b{color:var(--on-surface)} .demo-note a{color:inherit;text-decoration:underline}
  .demo-note button{margin-left:auto;background:none;border:1px solid currentColor;color:inherit;
    border-radius:var(--radius-pill);padding:2px 10px;font:500 12px/1 var(--font-sans);cursor:pointer}
  .card__link{margin-top:auto;font:500 13px/18px var(--font-sans);color:var(--primary)}
  footer{color:var(--on-surface-muted);font:400 12px/16px var(--font-sans);text-align:center;padding-top:var(--sp-2)}
  footer code{font-family:var(--font-mono)}
</style>
</head>
<body>
<div class="shell">
  <header class="appbar">
    <div class="appbar__row">
      <div>
        <h1><span class="accent">redevops.io</span> — Agentic Business OS</h1>
        <div class="appbar__sub">AI agents that run your billing, support, security, and growth — on proven open-source tools, on hardware you own.</div>
        <div class="appbar__tenant">Demo tenant: <b>Summit Roofing Co.</b> — a fictional roofing contractor running entirely on agents. Everything below is live on demo data.</div>
      </div>
      <div style="display:flex;align-items:center;gap:var(--sp-3);flex-wrap:wrap">
        <a href="https://github.com/redevops-io/agentic-os" target="_blank" rel="noopener" style="font:500 14px/1 var(--font-sans);color:var(--on-primary);background:var(--primary);padding:9px 16px;border-radius:var(--radius-pill)">Get started &#8599;</a>
        <a href="/overview" style="font:500 14px/1 var(--font-sans);color:var(--primary);background:var(--surface-container-high);border:1px solid var(--outline-variant);padding:9px 16px;border-radius:var(--radius-pill)">How it works</a>
        <span class="pill pill--success fleet-pill" id="summary"><span class="pill__dot"></span>loading…</span>
      </div>
    </div>
  </header>

  <div class="demo-note" id="demoNote">
    <span>Live demo on fictional <b>Summit Roofing Co.</b> data — real open-source cores, simulated business. Actions that move money or change infrastructure are gated and safe to explore.</span>
    <button onclick="document.getElementById('demoNote').remove()">dismiss</button>
  </div>

  <section class="band">
    <div class="card">
      <h2 class="card__title">Approvals — your one-click sign-offs</h2>
      <ul id="approvals"><li class="empty">checking…</li></ul>
      <a class="card__link" href="/overview#approvals">How approvals work &#8594;</a>
    </div>
    <div class="card">
      <h2 class="card__title">Cross-module workflows</h2>
      <ul id="workflows"></ul>
    </div>
  </section>

  <div id="groups" class="shell" style="gap:var(--sp-6)"></div>

  <footer>redevops.io — Agentic Business OS · self-hosted &amp; source-available · <a href="https://github.com/redevops-io/agentic-os" target="_blank" rel="noopener">source &#8599;</a></footer>
</div>

<script>
const WORKFLOWS = [
  { name: "New customer onboarding",
    steps: ["agentic-billing", "agentic-support", "agentic-books", "agentic-compliance"] },
  { name: "Storm-damage lead → booked job",
    steps: ["market-radar", "growth-engine", "agentic-support", "agentic-billing"] },
  { name: "Security incident",
    steps: ["edge-sentinel", "agentic-compliance"] },
];

// Functional groups, in display order (mirrors GROUPS in control_plane.py).
const GROUP_ORDER = [
  "Money",
  "Customers",
  "Security & Compliance",
  "Growth & Intelligence",
  "Build & Platform",
];

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function renderWorkflows() {
  const ul = document.getElementById("workflows");
  ul.innerHTML = "";
  WORKFLOWS.forEach(w => {
    const li = el("li");
    li.appendChild(el("span", "wf-name", w.name));
    li.appendChild(document.createElement("br"));
    li.appendChild(el("span", "wf-steps", w.steps.join(" → ")));
    ul.appendChild(li);
  });
}

function dotClass(health) {
  if (health === "up") return "dot up";
  if (health === "down") return "dot down";
  return "dot na";
}

function coreLabel(core) {
  // Pretty-print the OSS core name surfaced by each agent's /health.
  const map = {
    lago: "Lago", metabase: "Metabase", crowdsec: "CrowdSec",
    changedetection: "changedetection", umami: "Umami", postiz: "Postiz",
    chatwoot: "Chatwoot", openscap: "OpenSCAP", oscap: "OpenSCAP",
  };
  if (!core) return null;
  return map[String(core).toLowerCase()] || core;
}

function makeCard(m) {
  // Three kinds: real agent (has_agent), coming-soon (deploy=compose, no agent),
  // and tool (deploy=tool, e.g. sidekick).
  const hasAgent = !!m.has_agent;
  const isTool = m.deploy !== "compose";
  const card = el("div", "mcard");

  // Thumbnail (16:9 cover; links to live dashboard, or GitHub when there's none).
  const img = el("img", "thumb");
  img.src = "/assets/repos/" + m.name + ".png";
  img.alt = m.name;
  img.loading = "lazy";
  const imgLink = el("a");
  imgLink.href = hasAgent ? ("/m/" + m.name) : ("https://github.com/" + m.repo);
  if (!hasAgent) { imgLink.target = "_blank"; imgLink.rel = "noopener"; }
  imgLink.appendChild(img);
  card.appendChild(imgLink);

  const bodyEl = el("div", "body");
  const top = el("div", "top");
  top.appendChild(el("span", "name", m.name));
  const status = el("span", "status");
  status.appendChild(el("span", dotClass(hasAgent ? m.health : "na")));
  status.appendChild(el("span", null, isTool ? "tool" : (hasAgent ? m.health : "soon")));
  top.appendChild(status);
  bodyEl.appendChild(top);

  bodyEl.appendChild(el("span", "pain", m.pain));
  if (m.tagline) bodyEl.appendChild(el("div", "tagline", m.tagline));

  // Real OSS core badge: "core: Lago ✓" (connected) / "✕" (unreachable).
  if (hasAgent) {
    const core = coreLabel(m.core);
    if (core) {
      const cls = m.connected ? "pill pill--success" : "pill pill--danger";
      const mark = m.connected ? " ✓" : " ✕";
      const cp = el("span", cls);
      cp.appendChild(el("span", "pill__dot"));
      cp.appendChild(el("span", null, "core: " + core + mark));
      bodyEl.appendChild(cp);
    }
  } else if (m.deploy === "compose" && m.core) {
    const cp = el("span", "pill pill--neutral");
    cp.appendChild(el("span", "pill__dot"));
    cp.appendChild(el("span", null, m.core));
    bodyEl.appendChild(cp);
  }

  if (m.agents && m.agents.length) {
    const chips = el("div", "chips");
    m.agents.forEach(a => chips.appendChild(el("span", "chip", a)));
    bodyEl.appendChild(chips);
  }
  if (m.approval_required && m.approval_required.length) {
    bodyEl.appendChild(el("div", "approval-note", "approval-gated: " + m.approval_required.join(", ")));
  }
  card.appendChild(bodyEl);

  // Footer: primary filled-teal "Open dashboard" button; secondary "source" link.
  const foot = el("div", "foot");
  if (hasAgent) {
    const open = el("a", "btn-open", "Open dashboard");
    open.href = "/m/" + m.name;
    foot.appendChild(open);
  } else {
    foot.appendChild(el("span", "tool-note", isTool ? "CLI tool — no dashboard by design; see source" : "coming soon — on EC2"));
  }
  const src = el("a", "src", "source ↗");
  src.href = "https://github.com/" + m.repo;
  src.target = "_blank"; src.rel = "noopener";
  foot.appendChild(src);
  card.appendChild(foot);
  return card;
}

function renderFleet(mods) {
  const root = document.getElementById("groups");
  root.innerHTML = "";
  let up = 0, total = 0;

  const byGroup = {};
  mods.forEach(m => {
    if (m.has_agent) {
      total++;
      if (m.health === "up") up++;
    }
    const g = m.group || "Other";
    (byGroup[g] = byGroup[g] || []).push(m);
  });

  const order = GROUP_ORDER.slice();
  Object.keys(byGroup).forEach(g => { if (!order.includes(g)) order.push(g); });

  order.forEach(g => {
    const members = byGroup[g];
    if (!members || !members.length) return;
    const section = el("section", "group");
    section.appendChild(el("div", "group-label", g));
    const grid = el("div", "module-grid");
    members.forEach(m => grid.appendChild(makeCard(m)));
    section.appendChild(grid);
    root.appendChild(section);
  });

  const summary = document.getElementById("summary");
  summary.innerHTML = "";
  summary.appendChild(el("span", "pill__dot"));
  summary.appendChild(el("span", null, up + "/" + total + " modules up"));
}

async function pollFleet() {
  try {
    const r = await fetch("/api/fleet");
    if (r.ok) renderFleet(await r.json());
  } catch (e) { /* keep last render */ }
}

async function pollApprovals() {
  const ul = document.getElementById("approvals");
  try {
    const r = await fetch("/approvals");
    if (!r.ok) throw new Error("bad status");
    const list = await r.json();
    ul.innerHTML = "";
    if (!list.length) {
      ul.appendChild(el("li", "empty", "Nothing needs your sign-off right now — money, compliance, and infra actions pause here."));
      return;
    }
    list.forEach(a => {
      const li = el("li");
      li.appendChild(el("span", null, (a.module || "?") + ": " + (a.summary || a.action || "pending")));
      if (a.id) {
        li.appendChild(document.createElement("br"));
        li.appendChild(el("span", "meta", "id " + a.id));
      }
      // Hermes 0.17 safety scan: warn the approver before they click approve.
      if (a.findings && a.findings.length) {
        li.appendChild(document.createElement("br"));
        li.appendChild(el("span", "approval-note", "⚠ safety: " + a.findings.join("; ")));
      }
      ul.appendChild(li);
    });
  } catch (e) {
    ul.innerHTML = "";
    ul.appendChild(el("li", "empty", "nothing waiting on you"));
  }
}

renderWorkflows();
pollFleet();
pollApprovals();
setInterval(pollFleet, 5000);
setInterval(pollApprovals, 5000);
</script>
</body>
</html>
"""


class RunRequest(BaseModel):
    module: str
    question: str


@app.post("/agent/run", dependencies=[Depends(require_api_key), Depends(require_execution)])
def agent_run(req: RunRequest) -> dict:
    """Plan a module's answer through its Context Runtime tenant (no side effects)."""
    try:
        if req.module not in fleet.tenants:
            fleet.up(req.module)
        return fleet._plan(req.module, "", "answer", req.question)
    except (KeyError, ValueError) as e:
        raise HTTPException(404, str(e))


class OutcomeRequest(BaseModel):
    module: str
    question: str
    success: bool


@app.post("/agent/outcome", dependencies=[Depends(require_api_key)])
def agent_outcome(req: OutcomeRequest) -> dict:
    """Close the learning loop: report whether a planned answer succeeded so the
    module's tenant updates its policy. (This is how the fleet self-improves.)"""
    if req.module not in fleet.tenants:
        raise HTTPException(404, f"module {req.module} not deployed")
    reward = fleet.record_outcome(req.module, req.question, req.success)
    return {"module": req.module, "reward": reward, "policy": fleet.tenants[req.module].policy()}


@app.get("/agent/policy/{module}")
def agent_policy(module: str) -> dict:
    """The module tenant's current learned policy (best source bundle per intent)."""
    if module not in fleet.tenants:
        raise HTTPException(404, f"module {module} not deployed")
    return {"module": module, "policy": fleet.tenants[module].policy()}


# ──────────────────────────── vibexgen — video generation planning ────────────────────────────
from ..integrations.vibexgen import CRITERIA_WEIGHTS, SceneSpec, VibexgenPlanner

# `vibex` (the planner the routes below use) is built with the chat tenants' learning modes, further down: while frozen with
# CR_FROZEN_POLICY=default it reads no learned file either.


class ScenePayload(BaseModel):
    characters: list[str] = []
    lighting: str = ""
    scenery: str = ""
    motion: str = "static"
    style: str = "realistic"
    has_speech: bool = False

    def to_spec(self) -> SceneSpec:
        return SceneSpec(tuple(self.characters), self.lighting, self.scenery,
                         self.motion, self.style, self.has_speech)


class VibexScenarioReq(BaseModel):
    request: str
    candidates: list[str]


class VibexPlanReq(BaseModel):
    template: str
    scene: ScenePayload


class VibexScoreReq(BaseModel):
    template: str
    scene: ScenePayload
    scores: dict[str, float]
    gen_cost_usd: float = 0.0
    gen_latency_s: float = 0.0


@app.get("/vibex/criteria")
def vibex_criteria() -> dict:
    """The scoring criteria + weights — the UI renders one grading slider per criterion."""
    return {"criteria": CRITERIA_WEIGHTS}


@app.post("/vibex/scenario")
def vibex_scenario(req: VibexScenarioReq) -> dict:
    """Stage 1: pick the best of 2-3 candidate scenario texts BEFORE generating."""
    c = vibex.select_scenario(req.request, req.candidates)
    return {"index": c.index, "scenario": c.scenario, "predicted": c.predicted}


@app.post("/vibex/plan")
def vibex_plan(req: VibexPlanReq) -> dict:
    """Stage 2: the suggested generation chain for this template + scene (shown pre-generation)."""
    scene = req.scene.to_spec()
    chain = vibex.plan_chain(req.template, scene)
    return {"chain": chain.key, "engine": chain.engine, "mode": chain.mode, "model": chain.model,
            "steps": chain.steps, "resolution": chain.resolution,
            "est_cost_units": round(chain.cost_units(), 3),
            "suggestion": vibex.suggest(req.template, scene)}


@app.post("/vibex/score", dependencies=[Depends(require_api_key)])
def vibex_score(req: VibexScoreReq) -> dict:
    """Stage 3: record the user's multi-criteria scores → the policy learns."""
    scene = req.scene.to_spec()
    reward = vibex.record_scores(req.template, scene, req.scores, req.gen_cost_usd, req.gen_latency_s)
    return {"reward": reward, "suggestion": vibex.suggest(req.template, scene)}


@app.get("/vibex/scoreboard")
def vibex_scoreboard() -> dict:
    """Leaderboard of generation chains by learned score — for the UI scoreboard."""
    return {"leaderboard": vibex.leaderboard(), "by_context": vibex.scoreboard()}


# ──────────────────────────── LibreChat — retrieval tenants (learning opt-in; docs/chat-demo-learning-modes.md) ────────────────────────────
from ..integrations.librechat import LibreChatTenant   # noqa: E402

# ── Nemotron embedding arm (opt-in, CR_NEMOTRON=1) ────────────────────────────────────────
# Nemotron-3-Embed-8B (RTEB #1, 4096-d) as the vector encoder, served over an OpenAI-compatible
# /v1/embeddings endpoint (NIM/vLLM on GPU). CR_NEMOTRON=1 is the friendly switch — normalize it to
# the redevops-rag backend var so BOTH encoder arms agree: the DIVER arm (store_diver → make_embedder,
# reads REDEVOPS_RAG_EMBED_BACKEND) and the vector/hybrid arm (store_semantic._nemotron_selected).
# Opt-in + heavier than the cheap bge default — enable it to A/B, not blindly (see benchmarks/eval_embedders.py).
if os.getenv("CR_NEMOTRON", "").strip().lower() in ("1", "true", "yes", "on"):
    os.environ.setdefault("REDEVOPS_RAG_EMBED_BACKEND", "nemotron")

# ── DIVER temporal-reasoning arm (opt-in, CR_DIVER=1) ─────────────────────────────────────
# redevops-rag's diver_search wired as the HopRouter `temporal` slot: query-expand → hybrid →
# listwise rerank, driven by the reasoning upstream (KIMI). Needs the [rag] extra
# (sentence-transformers + a bge model); with CR_DIVER=1 and the extra missing, start-up fails.
def _make_reason_llm():
    """reason_llm(system, user) -> str bound to the reasoning upstream (KIMI/CR_UPSTREAM_*).
    None when no upstream is configured, so DIVER degrades to plain hybrid."""
    base = os.getenv("CR_UPSTREAM_BASE_URL", "").rstrip("/")
    if not base:
        return None
    model = os.getenv("CR_DIVER_MODEL") or os.getenv("CR_UPSTREAM_MODEL", "") or "default"

    def _reason(system: str, user: str) -> str:
        try:
            import httpx
            headers = {"Content-Type": "application/json"}
            if k := os.getenv("CR_UPSTREAM_API_KEY"):
                headers["Authorization"] = f"Bearer {k}"
            r = httpx.post(base + "/chat/completions", timeout=180, headers=headers, json={
                "model": model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "max_tokens": int(os.getenv("CR_DIVER_MAX_TOKENS", "4096")),
                "temperature": float(os.getenv("CR_UPSTREAM_TEMPERATURE", "1"))})
            return (r.json()["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            return ""
    return _reason


class DiverUnavailableError(RuntimeError):
    """CR_DIVER=1 asked for the DIVER temporal arm and it cannot be built here."""


def _maybe_diver_temporal(tenant_id: str = ""):
    """The DIVER temporal RetrieverPlugin when CR_DIVER=1, else None.

    With CR_DIVER=1 and the arm impossible to build (the [rag] extra, sentence-transformers or the bge model missing),
    start-up fails with DiverUnavailableError naming the cause. It used to return None, so the `temporal` route fell back
    to single-hop while the deployment still said CR_DIVER=1. Without CR_DIVER nothing changes.

    When CR_DIVER_DB_DIR is set, each tenant's bge store persists to
    ``<dir>/diver_<tenant>.duckdb`` — so a pre-built index survives restarts and the corpus is
    embedded once, not on every boot (see DiverTemporalRetriever.index)."""
    if os.getenv("CR_DIVER", "").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    try:
        from ..adapters.store_diver import DiverTemporalRetriever
        db_dir = os.getenv("CR_DIVER_DB_DIR", "").strip()
        db_path = ":memory:"
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)   # DuckDB won't create a missing parent dir
            db_path = os.path.join(db_dir, f"diver_{tenant_id or 'default'}.duckdb")
        return DiverTemporalRetriever(_make_reason_llm(), db_path=db_path)
    except Exception as exc:
        raise DiverUnavailableError(
            f"CR_DIVER=1 but the DIVER temporal arm cannot be built ({type(exc).__name__}: {exc}). Install the rag "
            "extra (redevops-rag with sentence-transformers and its bge model), or unset CR_DIVER.") from exc


# Opt into deterministic semantic retrieval (embeddings ⊕ BM25) when CR_EMBEDDINGS=1 and
# the [embeddings] extra is installed — otherwise pure BM25. Embedding the corpus at index
# time is costly, so it's opt-in.
_lc_retriever = None
if os.getenv("CR_EMBEDDINGS") == "1":
    try:
        from ..adapters.store_semantic import HybridRetriever, embeddings_available
        if embeddings_available():
            _lc_retriever = HybridRetriever()
    except Exception:
        _lc_retriever = None

# Route community/graph to their real retrievers (not the bm25/vector/hybrid fallback), so
# the transparency panel shows all FIVE methods genuinely diverging. The HopRouter feeds the
# same corpus to each via index(); community/graph build lazily on first use.
if _lc_retriever is not None:
    _lc_temporal = _maybe_diver_temporal()    # outside the guard below: a missing DIVER arm must not pass silently
    try:
        from ..adapters.store_community import CommunityRetriever
        from ..adapters.store_hipporag import SimGraphRetriever
        from ..adapters.store_router import HopRouterRetriever
        _lc_retriever = HopRouterRetriever(single_hop=_lc_retriever,
                                           graph=SimGraphRetriever([]),
                                           community=CommunityRetriever([]),
                                           temporal=_lc_temporal)
    except Exception:
        pass  # keep the plain hybrid retriever if graph/community can't load

# Heterogeneous multi-source retrieval (opt-in via CR_SHARDS): when a deployment's corpus is
# a MIX of very different domains (finance, medical, personal notes), index each source as
# its own shard and fan out in parallel, then route to the domain the query belongs to
# (coverage routing) instead of fusing everything — which the evidence shows drives
# cross-domain noise to zero. This puts the whitepaper's heterogeneous-source capability on
# the live path. Format: CR_SHARDS="finance:/data/fin,medical:/data/med" (or bare dirs).
_shards_spec = os.getenv("CR_SHARDS", "")
if _shards_spec:
    from ..adapters.store_inmemory import InMemoryStore
    from ..scheduler.parallel_fusion import ShardedRetriever
    _shards = []
    for _spec in _shards_spec.split(","):
        _spec = _spec.strip()
        if not _spec:
            continue
        _name, _sep, _path = _spec.partition(":")
        if not _sep:   # bare dir → derive a source name from the folder
            _name, _path = (os.path.basename(_name.rstrip("/")) or "shard"), _name
        if os.path.isdir(_path):
            try:
                _shard = InMemoryStore([], source=_name)
                _shard.index(_path)
                _shards.append(_shard)
            except Exception:
                pass
    if _shards:
        _lc_retriever = ShardedRetriever(
            _shards, router=os.getenv("CR_SHARD_ROUTER", "coverage"),
            route_margin=float(os.getenv("CR_ROUTE_MARGIN", "0.15")))

# Cross-language search (opt-in via CR_QUERY_LANGS, e.g. "ru" or "ru,en"): a query is
# expanded with LLM translations into the corpus language(s) BEFORE retrieval, so an
# English question matches a Russian corpus (no retrieval method can bridge languages —
# it must happen on the query side). Uses the same upstream as the shim; cached; fail-open.
_QUERY_LANGS = [s.strip() for s in os.getenv("CR_QUERY_LANGS", "").split(",") if s.strip()]
_xlate_cache: dict[tuple[str, str], str] = {}


def _translate_query(text: str, lang: str) -> str:
    key = (lang, text)
    if key in _xlate_cache:
        return _xlate_cache[key]
    base = os.getenv("CR_UPSTREAM_BASE_URL", "").rstrip("/")
    out = ""
    if base:
        try:
            import httpx
            headers = {"Content-Type": "application/json"}
            if k := os.getenv("CR_UPSTREAM_API_KEY"):
                headers["Authorization"] = f"Bearer {k}"
            # generous timeout: reasoning upstreams take tens of seconds to expand a query.
            r = httpx.post(base + "/chat/completions", timeout=120, headers=headers, json={
                # a FAST (non-reasoning) model via CR_QUERY_XLATE_MODEL keeps expansion snappy —
                # reasoning models can take 60s+ per query. Falls back to the answer upstream.
                "model": os.getenv("CR_QUERY_XLATE_MODEL") or os.getenv("CR_UPSTREAM_MODEL", "") or "default",
                "messages": [{"role": "user", "content":
                              f"Expand a search query for a document index. Translate the KEY "
                              f"search terms of the query into {lang} (base/nominative form) and "
                              f"add a few closely-related {lang} terms a matching document would "
                              f"use. Output ONLY the terms, space-separated — no sentences, no "
                              f"punctuation, no notes.\n\nQuery: {text}"}],
                # dedicated (generous) budget: reasoning upstreams (kimi-k2.6) return EMPTY
                # if they exhaust tokens mid-reasoning, and this is cached so cost is one-off.
                "max_tokens": int(os.getenv("CR_QUERY_XLATE_MAX_TOKENS", "4096")),
                "temperature": float(os.getenv("CR_UPSTREAM_TEMPERATURE", "1"))})
            out = (r.json()["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            out = ""
    if out:  # cache successes only — a transient failure must NOT permanently disable expansion
        _xlate_cache[key] = out
    return out


# primary script per language → skip translating a query that is ALREADY in that script
# (a Russian query must not be "translated to Russian" — that just adds LLM latency).
_LANG_SCRIPT = {"ru": "Ѐ-ӿ", "uk": "Ѐ-ӿ", "bg": "Ѐ-ӿ",
                "zh": "一-鿿", "ja": "぀-ヿ", "ko": "가-힯",
                "ar": "؀-ۿ", "el": "Ͱ-Ͽ", "he": "֐-׿"}


def _already_in_script(text: str, lang: str) -> bool:
    import re
    rng = _LANG_SCRIPT.get(lang.lower())
    return bool(rng and re.search(f"[{rng}]", text))


def _make_query_expander(langs: list[str]):
    """A cross-language query expander bound to a specific target-language set: the query is
    expanded with translated terms into each `lang` before retrieval (so e.g. a Spanish question
    matches an English corpus). Returns None when `langs` is empty (no expansion). Per-tenant, so
    a multi-corpus deployment can bridge different languages per model (CR_TENANT_LANGS)."""
    langs = [l for l in (langs or []) if l]
    if not langs:
        return None

    def _expand(text: str) -> str:
        parts = [text]
        for lang in langs:
            if _already_in_script(text, lang):
                continue  # already in this language — no cross-language expansion needed
            t = _translate_query(text, lang)
            if t and t.lower() != text.lower():
                parts.append(t)
        return " ".join(parts)

    return _expand


# Backward-compatible global expander (used by the legacy single tenant): CR_QUERY_LANGS applies
# to every tenant unless a tenant overrides it via CR_TENANT_LANGS (parsed in the multi-tenant block).
_query_expander = _make_query_expander(_QUERY_LANGS)


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


# ── Multimodal (Phase 2a): opt-in cross-modal IMAGE retrieval as a routable method (CR_MULTIMODAL=1).
# A text query can retrieve images/diagrams/frames via a CLIP/SigLIP text↔image joint space; the
# bandit gets an `image` arm and the planner decides when visual retrieval is worth paying for.
from ..integrations.librechat import DEFAULT_STRATEGIES as _BASE_STRATEGIES  # noqa: E402
from ..integrations.librechat import IMAGE_STRATEGY as _IMAGE_STRATEGY  # noqa: E402
from ..integrations.librechat import TEMPORAL_STRATEGY as _TEMPORAL_STRATEGY  # noqa: E402

_lc_strategies = _BASE_STRATEGIES
if _flag("CR_MULTIMODAL"):
    from ..adapters.store_image import ImageRetriever
    from ..adapters.store_inmemory import InMemoryStore as _InMem
    from ..adapters.store_multimodal import MultimodalRetriever
    _lc_retriever = MultimodalRetriever(text=_lc_retriever or _InMem([]), image=ImageRetriever())
    _lc_strategies = _lc_strategies + (_IMAGE_STRATEGY,)    # give the bandit the image arm
if _flag("CR_DIVER"):
    _lc_strategies = _lc_strategies + (_TEMPORAL_STRATEGY,)  # give the bandit the DIVER temporal arm


# ── Learning modes for the chat tenants (docs/chat-demo-learning-modes.md) ──
# CR_LEARNING_FROZEN fails closed here: the service learns only when it is explicitly 0, false or off. Unset, or any other
# value, means frozen, which stops every learned value the chat tenants feed (bandit, quality ledger, calibration rows,
# cost-model statistics). The service does not rely on the library's default (learning_frozen(), which is permissive for
# embedding code): it passes its mode explicitly, to every learner it builds (frozen=) and to every request it serves.
# CR_FROZEN_POLICY says what decides while it is on: `default` (also when unset: a missing setting fails closed) serves
# the declared default retrieval strategy and reads no learned state at all (no bandit policy, no quality ledger, no
# calibration map), so files left by earlier learning neither decide nor change; `learned` serves what was learned and an
# operator approved, read from the state directory, and falls back to the fixed default when there is none.
# CR_FROZEN_POLICY has no effect while learning is on. Wherever learned state is read, only an approved, versioned file of
# the tenant's scope is loaded; anything else is quarantined (learning/state.py).
from ..integrations.librechat import RetrievalStrategy as _RetrievalStrategy  # noqa: E402

def _learned_state_file(name: str) -> str | None:
    """The path of a chat tenant's learned-state file under the state directory, or None when learned state is not used."""
    return None if _frozen_serves_default() else str(fleet.home / name)


def _bandit_for(arms, name: str, *, tenant: str, epsilon: float = 0.12, max_age_s: float | None = None):
    """A learner for a persisted policy in this service. Only an operator-approved, versioned learned-state file of this
    tenant's scope is loaded (learning/state.py); anything else under ``name`` (files written before the versioned header
    existed, another tenant's, unapproved ones) is quarantined: left in place, not loaded, never written over, reported in
    the log and counted by /learning/status. It is frozen from the start unless this service learns (_learning_mode).
    ``max_age_s`` is its retention (``_learned_retention_s`` for the chat tenants): a context unchanged for longer is
    forgotten and never decides."""
    from ..integrations.bandit import EpsilonGreedyBandit
    return EpsilonGreedyBandit(arms, epsilon=epsilon, persist_path=_learned_state_file(name), scope={"tenant": tenant},
                               require_approved=True, frozen=_learning_mode()[0], max_age_s=max_age_s)


def _fixed_strategy(strategies, bandit=None, quality_ledger=None, *, quality_routing: bool = False) -> _RetrievalStrategy | None:
    """The strategy served while frozen with CR_FROZEN_POLICY=default: the declared default (hybrid, k=5, no rerank). Also
    while frozen with CR_FROZEN_POLICY=learned when no approved learned state that chooses an arm was loaded (none on disk,
    or only quarantined files): learning was asked to decide without valid, approved state, so the fixed default does, and
    the log says so. A loaded quality ledger counts only with quality routing on: only then does it choose an arm."""
    default = _RetrievalStrategy()
    default = default if default in strategies else strategies[0]
    if _frozen_serves_default():
        return default
    ledger_chooses = quality_routing and bool(getattr(quality_ledger, "loaded", False))
    if _learning_mode()[0] and bandit is not None and not bandit.loaded and not ledger_chooses:
        import logging
        logging.getLogger("context_runtime.learning").warning(
            "CR_FROZEN_POLICY=learned but no approved learned state was loaded for %s (%s); serving the fixed default "
            "strategy %s instead", bandit.scope.get("tenant", "a tenant"),
            f"quarantined: {bandit.quarantined}" if bandit.quarantined else "no state on disk", default.key)
        return default
    return None



def _unscoped_fallback(strategies) -> _RetrievalStrategy | None:
    """While frozen with CR_FROZEN_POLICY=learned: the fixed default, served by a chat tenant for each request whose context
    holds no learned evidence in the tenant's learning scope (LibreChatTenant.unscoped_fallback). Missing evidence is not a
    match: a loaded file's other scopes and contexts never stand in for it. None in every other mode."""
    if not _learning_mode()[0] or _frozen_serves_default():
        return None
    default = _RetrievalStrategy()
    return default if default in strategies else strategies[0]

# The other learners this process persists follow the same modes: frozen with CR_FROZEN_POLICY=default, no learned file is
# read for the vibexgen planner or the module fleet's tenants either (their policies start unlearned and nothing is written;
# the fleet's mode is set before fleet.up(), above). Where a file is read, only an approved one of the right scope is loaded.
from ..integrations.vibexgen import DEFAULT_CHAINS as _VIBEX_CHAINS  # noqa: E402

vibex = VibexgenPlanner(runtime=fleet.runtime,   # shares the fleet's cost model; learning survives restarts
                        bandit=_bandit_for(_VIBEX_CHAINS, "vibex_bandit.json", tenant="vibexgen"))


# ── Learning scope and retention for the chat tenants (docs/chat-demo-learning-modes.md) ──
# Every chat tenant learns in a scope (learning/scope.py): what it learns under one model, prompt, set of strategies,
# tenant, corpus, authorization boundary and reward definition never updates or informs another. The tenant adds its own
# strategies, ingested corpus manifests and reward definition (judge, β, signal table, calibration map) to the components
# below, so a change to any of them starts from no evidence; files from before scoping are never read by a scoped tenant.
CHAT_SYSTEM_PROMPT = ("You are a helpful assistant. Answer using the RETRIEVED CONTEXT below when "
                      "relevant, citing [n]. If it is insufficient, say so.\n\n"
                      "RETRIEVED CONTEXT:\n{context}")
LEARNED_RETENTION_DEFAULT_DAYS = 90
LEARNED_RETENTION_MAX_DAYS = 365


def _learning_scope_for(tenant_id: str, corpus: str = ""):
    """The configured part of a chat tenant's learning scope. The model is CR_LEARNING_MODEL_FINGERPRINT (a fingerprint,
    or a model id and version), else the upstream model id; the corpus is CR_CORPUS_VERSION when set, plus what the
    tenant was configured with (its ingested manifests are added by the tenant). The authorization boundary is the tenant:
    every credential bound to a tenant sees the same corpus."""
    from ..learning.scope import LearningScope, digest_text
    from ..integrations.librechat import REWARD_VERSION, STRATEGY_VERSION
    upstream = os.getenv("CR_UPSTREAM_MODEL", "").strip()
    model = os.getenv("CR_LEARNING_MODEL_FINGERPRINT", "").strip() or (f"model:{upstream}" if upstream else "model:none")
    corpus_version = os.getenv("CR_CORPUS_VERSION", "").strip() or "unversioned"
    return LearningScope(model=model[:300], prompt=digest_text(CHAT_SYSTEM_PROMPT), strategy=STRATEGY_VERSION,
                         workload=f"tenant:{tenant_id}"[:300], corpus=f"{corpus_version}:{digest_text(corpus)}"[:300],
                         authz=f"tenant:{tenant_id}"[:300], reward=REWARD_VERSION)


def _learned_retention_s() -> float:
    """How long a learned context is kept without a change: CR_LEARNING_MAX_AGE_DAYS, a whole number of days from 1 to
    365, default 90. Older contexts are forgotten (a ledger reset from source "retention") and never decide."""
    import math
    raw = os.getenv("CR_LEARNING_MAX_AGE_DAYS", "").strip() or str(LEARNED_RETENTION_DEFAULT_DAYS)
    try:
        days = float(raw)
    except ValueError:
        days = math.nan
    if not (math.isfinite(days) and days == int(days) and 1 <= days <= LEARNED_RETENTION_MAX_DAYS):
        raise RuntimeError(f"CR_LEARNING_MAX_AGE_DAYS must be a whole number of days from 1 to {LEARNED_RETENTION_MAX_DAYS}; "
                           f"the default is {LEARNED_RETENTION_DEFAULT_DAYS}")
    return int(days) * 86400.0


class _RetainedDecisionStore:
    """A decision store whose retention holds while the service runs. ``JsonlDecisionStore`` drops expired records only
    when ``purge_expired()`` is called, so a store purged only at start-up kept them for as long as the process ran.
    This purges every ``every_s`` seconds (a daemon thread) and after a write once that interval has passed. A failed
    purge is logged, retried at the next interval, and never loses the record that was just written."""

    def __init__(self, store, every_s: float, clock=None, start: bool = True):
        import threading
        import time
        self.store = store
        self.every_s = float(every_s)
        self.clock = clock or time.time
        self._next = self.clock() + self.every_s
        self._lock = threading.Lock()
        if start:
            threading.Thread(target=self._run, name="cr-decision-retention", daemon=True).start()

    def __call__(self, record: dict) -> None:
        self.store(record)
        self.purge_if_due()

    def purge_if_due(self) -> bool:
        now = self.clock()
        with self._lock:
            if now < self._next:
                return False
            self._next = now + self.every_s
        try:
            self.store.purge_expired()
        except Exception:                                       # noqa: BLE001 — retention never breaks serving
            import logging
            logging.getLogger("context_runtime.decision_log").warning(
                "purging expired decision records failed; retried at the next interval", exc_info=True)
        return True

    def _run(self) -> None:
        import time
        while True:
            time.sleep(self.every_s)
            self.purge_if_due()


DECISION_RETENTION_DEFAULT_DAYS = 30
DECISION_RETENTION_MAX_DAYS = 90
_RETENTION_AUTH_ENV = ("CR_DECISION_LOG_RETENTION_AUTHORIZED_BY", "CR_DECISION_LOG_RETENTION_AUTHORIZED_AT",
                       "CR_DECISION_LOG_RETENTION_REASON")


def _decision_retention() -> dict:
    """The retention policy for evaluation records, from the environment. 30 days by default. Up to 90 days only with a
    complete authorization: who (a role or ticket, not a personal address), when (ISO-8601) and why, one line each, in
    CR_DECISION_LOG_RETENTION_AUTHORIZED_BY / _AUTHORIZED_AT / CR_DECISION_LOG_RETENTION_REASON. Anything else is
    refused, so the service does not start with a retention nobody approved."""
    import math
    from datetime import datetime
    raw = os.getenv("CR_DECISION_LOG_MAX_AGE_DAYS", "").strip() or str(DECISION_RETENTION_DEFAULT_DAYS)
    try:
        days = float(raw)
    except ValueError:
        days = math.nan
    if not (math.isfinite(days) and days == int(days) and 1 <= days <= DECISION_RETENTION_MAX_DAYS):
        raise RuntimeError(f"CR_DECISION_LOG_MAX_AGE_DAYS must be a whole number of days from 1 to "
                           f"{DECISION_RETENTION_MAX_DAYS}; the default is {DECISION_RETENTION_DEFAULT_DAYS}")
    days = int(days)
    values = {name: os.getenv(name, "").strip() for name in _RETENTION_AUTH_ENV}
    authorization = None
    if days > DECISION_RETENTION_DEFAULT_DAYS:
        problems = []
        for name, value in values.items():
            if not value:
                problems.append(f"{name} is required")
            elif "\n" in value or "\r" in value or len(value) > 500:
                problems.append(f"{name} must be one line of at most 500 characters")
        at = values["CR_DECISION_LOG_RETENTION_AUTHORIZED_AT"]
        if at and not problems:
            try:
                datetime.fromisoformat(at.replace("Z", "+00:00"))
            except ValueError:
                problems.append("CR_DECISION_LOG_RETENTION_AUTHORIZED_AT must be an ISO-8601 time")
        if problems:
            raise RuntimeError(f"CR_DECISION_LOG_MAX_AGE_DAYS={days} is over {DECISION_RETENTION_DEFAULT_DAYS} days and "
                               "needs a complete authorization (who, when, why): " + "; ".join(problems))
        by, at, reason = (values[n] for n in _RETENTION_AUTH_ENV)
        authorization = {"authorized_by": by, "authorized_at": at, "reason": reason}
    return {"retention_days": days, "authorization": authorization}


def _decision_log_for(tenant_id: str, sfx: str):
    """Opt-in evaluation records for a chat tenant (CR_DECISION_LOG=1): decisions and judged outcomes, no learning.
    Needs a secret CR_DECISION_LOG_SALT (contexts are stored only as salted digests). Records older than the retention
    (``_decision_retention``: 30 days, up to 90 with an authorization) are purged at start-up and at least once an hour
    while the service runs. The effective retention and its authorization are logged at start-up and shown by
    /librechat/explain; the salt never is."""
    if not _flag("CR_DECISION_LOG"):
        return None
    salt = os.getenv("CR_DECISION_LOG_SALT", "")
    if not salt:
        raise RuntimeError("CR_DECISION_LOG=1 needs CR_DECISION_LOG_SALT: decision records keep contexts only as salted digests")
    retention = _decision_retention()
    from ..optimizer.decision_log import DecisionLog, JsonlDecisionStore
    max_age_s = retention["retention_days"] * 86400
    store = JsonlDecisionStore(str(fleet.home / f"librechat_decisions{sfx}.jsonl"), max_age_s=max_age_s)
    store.purge_expired()
    sink = _RetainedDecisionStore(store, every_s=min(3600.0, max_age_s))
    sink.retention = retention
    auth = retention["authorization"]
    import logging
    logging.getLogger("context_runtime.decision_log").warning(
        "evaluation records on for tenant %s: kept %d days%s", tenant_id, retention["retention_days"],
        f" (authorized by {auth['authorized_by']} at {auth['authorized_at']}: {auth['reason']})" if auth else "")
    return DecisionLog(sink, tenant=tenant_id, salt=salt)


# ── DSpark-inspired opt-in: score calibration + load-aware depth (all default-off) ──
from ..costmodel.profile import CostProfile  # noqa: E402
from ..integrations.calibration import CalibrationLog, CalibrationMap  # noqa: E402
from ..integrations.loadmeter import LoadMeter  # noqa: E402

_calib_path = os.getenv("CR_CALIBRATION_PATH", str(fleet.home / "librechat_calibration.json"))
_lc_tenant_id = os.getenv("CR_SHIM_MODEL_ID", "context-runtime")
_calib_map = (None if _frozen_serves_default()                        # loaded only if approved and fit for this tenant
              else CalibrationMap.load(_calib_path, require_approved=True, scope={"tenant": _lc_tenant_id}))
_calib_log = CalibrationLog(str(fleet.home / "librechat_calib_log.jsonl")) if _flag("CR_CALIBRATE") else None
_load_meter = LoadMeter(mid=int(os.getenv("CR_LOAD_MID", "4")),
                        hi=int(os.getenv("CR_LOAD_HI", "12"))) if _flag("CR_LOAD_AWARE") else None
_cost_profile = CostProfile(os.getenv("CR_COST_PROFILE")) if os.getenv("CR_COST_PROFILE") else None
_abstain_threshold = float(os.environ["CR_ABSTAIN_THRESHOLD"]) if os.getenv("CR_ABSTAIN_THRESHOLD") else None

# Quality ledger: tracks per-(ctx, arm) QUALITY apart from cost — powers EXPLAIN's decision
# rationale and, with CR_QUALITY_ROUTING=1, routes on learned quality instead of cost-blended reward.
from ..quality import QualityLedger  # noqa: E402
_quality_routing = _flag("CR_QUALITY_ROUTING")
_quality_ledger = (QualityLedger(path=_learned_state_file("librechat_quality.json"), scope={"tenant": _lc_tenant_id},
                                 require_approved=True, frozen=_learning_mode()[0])
                   if _quality_routing or _flag("CR_QUALITY") else None)
_lc_bandit = _bandit_for(_lc_strategies, "librechat_bandit.json", tenant=_lc_tenant_id, max_age_s=_learned_retention_s())

librechat = LibreChatTenant(runtime=fleet.runtime,   # shares the fleet cost model + persists its policy
                            retriever=_lc_retriever, strategies=_lc_strategies,
                            query_expander=_query_expander if _QUERY_LANGS else None,
                            bandit=_lc_bandit,
                            calibration=_calib_map, calib_log=_calib_log, load_meter=_load_meter,
                            cost_profile=_cost_profile, load_aware=_flag("CR_LOAD_AWARE"),
                            abstain_threshold=_abstain_threshold,
                            reward_beta=float(os.getenv("CR_REWARD_BETA", "0.5")),
                            quality_ledger=_quality_ledger, quality_routing=_quality_routing,
                            fixed_strategy=_fixed_strategy(_lc_strategies, _lc_bandit, _quality_ledger,
                                                           quality_routing=_quality_routing),
                            decision_log=_decision_log_for(_lc_tenant_id, ""),
                            learning_scope=_learning_scope_for(_lc_tenant_id, os.getenv("CR_CORPUS_DIR", "")),
                            learned_max_age_s=_learned_retention_s(),
                            unscoped_fallback=_unscoped_fallback(_lc_strategies))
_lc_corpus = os.getenv("CR_CORPUS_DIR", "")
if _lc_corpus and os.path.isdir(_lc_corpus) and not _shards_spec:   # shards self-index at build
    try:
        librechat.ingest(_lc_corpus)   # ingest a pre-built normalized corpus at startup
    except Exception:
        pass


# ── Multi-corpus tenants (opt-in via CR_TENANTS) ──────────────────────────────────────────
# One control plane can expose several corpus-scoped models. Each model id in the chat dropdown
# is its OWN Context Runtime tenant: own retriever, own learned policy/quality/calibration files,
# own corpus (or heterogeneous shard mix). The chat shim (/v1) and the Query Board (/librechat/*)
# both route by model id, so the transparency panel always reflects the corpus the visitor picked.
#
#   CR_TENANTS="context-runtime-finance=/corpus | context-runtime-medical=/med
#               | context-runtime-mixed=shards(finance:/corpus,medical:/med)"
#
# '|'-separated `id=spec`; a bare path ⇒ single-corpus tenant; `shards(a:/p1,b:/p2)` ⇒ a
# coverage-routed heterogeneous mix (the whitepaper's cross-domain-noise-22→0 win). Unset ⇒ the
# single legacy tenant `librechat` (id = CR_SHIM_MODEL_ID) built above, so existing deploys/tests
# are unaffected.

def _parse_tenant_langs(spec: str) -> dict[str, list[str]]:
    """CR_TENANT_LANGS → {tenant_id: [langs]} — per-tenant cross-language expansion. A query to
    that model is expanded with translated terms into its langs before retrieval, so e.g. a Spanish
    speaker can search an English corpus. Format: 'context-runtime-finance=es | other=ru,en'
    ('|'-separated id=comma-langs). Overrides the global CR_QUERY_LANGS for the listed tenants."""
    out: dict[str, list[str]] = {}
    for entry in spec.split("|"):
        entry = entry.strip()
        if not entry:
            continue
        tid, sep, langs = entry.partition("=")
        tid = tid.strip()
        if not sep or not tid:
            continue
        out[tid] = [l.strip() for l in langs.split(",") if l.strip()]
    return out


_TENANT_LANGS = _parse_tenant_langs(os.getenv("CR_TENANT_LANGS", ""))


def _parse_tenants_spec(spec: str) -> list[tuple[str, str, str]]:
    """CR_TENANTS → [(tenant_id, corpus_dir, shards_spec)]. Exactly one of corpus_dir/shards_spec
    is set per entry (shards_spec is the text inside `shards(...)`)."""
    out: list[tuple[str, str, str]] = []
    for entry in spec.split("|"):
        entry = entry.strip()
        if not entry:
            continue
        tid, sep, body = entry.partition("=")
        tid, body = tid.strip(), body.strip()
        if not sep or not tid:
            continue
        low = body.lower()
        if low.startswith("shards(") and body.endswith(")"):
            out.append((tid, "", body[len("shards("):-1].strip()))
        else:
            out.append((tid, body, ""))
    return out


def _build_lc_retriever(shards_spec: str = "", tenant_id: str = ""):
    """A fresh LibreChat retriever built the same way the single-tenant path builds `_lc_retriever`
    (hybrid→HopRouter base, optional coverage-routed shards, optional multimodal wrap) — one per
    tenant so each corpus is indexed independently."""
    retr = None
    temporal = None
    if os.getenv("CR_EMBEDDINGS") == "1":
        try:
            from ..adapters.store_semantic import HybridRetriever, embeddings_available
            if embeddings_available():
                retr = HybridRetriever()
        except Exception:
            retr = None
    if retr is not None:
        temporal = _maybe_diver_temporal(tenant_id)    # outside the guard: a missing DIVER arm must not pass silently
        try:
            from ..adapters.store_community import CommunityRetriever
            from ..adapters.store_hipporag import SimGraphRetriever
            from ..adapters.store_router import HopRouterRetriever
            retr = HopRouterRetriever(single_hop=retr, graph=SimGraphRetriever([]),
                                      community=CommunityRetriever([]), temporal=temporal)
        except Exception:
            pass
    if shards_spec:
        from ..adapters.store_inmemory import InMemoryStore
        from ..scheduler.parallel_fusion import ShardedRetriever
        shards = []
        for _spec in shards_spec.split(","):
            _spec = _spec.strip()
            if not _spec:
                continue
            _name, _sep, _path = _spec.partition(":")
            if not _sep:   # bare dir → derive a source name from the folder
                _name, _path = (os.path.basename(_name.rstrip("/")) or "shard"), _name
            if os.path.isdir(_path):
                try:
                    _sh = InMemoryStore([], source=_name)
                    _sh.index(_path)
                    shards.append(_sh)
                except Exception:
                    pass
        if shards:
            retr = ShardedRetriever(shards, router=os.getenv("CR_SHARD_ROUTER", "coverage"),
                                    route_margin=float(os.getenv("CR_ROUTE_MARGIN", "0.15")))
            if temporal is not None:
                # The shards replace the router that held the DIVER arm, so this tenant's `temporal` queries are
                # answered by the shards' own ranking. Said once at start-up, so it is not mistaken for DIVER.
                import logging
                logging.getLogger("context_runtime.diver").warning(
                    "tenant %s: CR_DIVER=1 but the tenant is sharded (shards(...) in CR_TENANTS); its temporal "
                    "queries use the shards' ranking, not DIVER", tenant_id or "default")
    if _flag("CR_MULTIMODAL"):
        from ..adapters.store_image import ImageRetriever
        from ..adapters.store_inmemory import InMemoryStore as _InMem
        from ..adapters.store_multimodal import MultimodalRetriever
        retr = MultimodalRetriever(text=retr or _InMem([]), image=ImageRetriever())
    return retr


def _make_tenant(retriever, *, tenant_id: str, corpus: str = "") -> LibreChatTenant:
    """A LibreChatTenant sharing this deployment's cost/load config but with its OWN policy,
    quality-ledger and calibration files (each corpus learns independently) and its OWN
    cross-language config (CR_TENANT_LANGS, falling back to the global CR_QUERY_LANGS)."""
    sfx = f"_{tenant_id}"
    calib_path = _learned_state_file(f"librechat_calibration{sfx}.json")
    calib_map = CalibrationMap.load(calib_path, require_approved=True, scope={"tenant": tenant_id}) if calib_path else None
    calib_log = CalibrationLog(str(fleet.home / f"librechat_calib_log{sfx}.jsonl")) if _flag("CR_CALIBRATE") else None
    quality_routing = _flag("CR_QUALITY_ROUTING")
    q_ledger = (QualityLedger(path=_learned_state_file(f"librechat_quality{sfx}.json"), scope={"tenant": tenant_id},
                              require_approved=True, frozen=_learning_mode()[0])
                if quality_routing or _flag("CR_QUALITY") else None)
    bandit = _bandit_for(_lc_strategies, f"librechat_bandit{sfx}.json", tenant=tenant_id, max_age_s=_learned_retention_s())
    langs = _TENANT_LANGS.get(tenant_id, _QUERY_LANGS)   # per-tenant cross-language, else the global default
    return LibreChatTenant(
        runtime=fleet.runtime, retriever=retriever, strategies=_lc_strategies,
        query_expander=_make_query_expander(langs),
        bandit=bandit,
        calibration=calib_map, calib_log=calib_log, load_meter=_load_meter,
        cost_profile=_cost_profile, load_aware=_flag("CR_LOAD_AWARE"),
        abstain_threshold=_abstain_threshold,
        reward_beta=float(os.getenv("CR_REWARD_BETA", "0.5")),
        quality_ledger=q_ledger, quality_routing=quality_routing,
        fixed_strategy=_fixed_strategy(_lc_strategies, bandit, q_ledger, quality_routing=quality_routing),
        decision_log=_decision_log_for(tenant_id, sfx),
        learning_scope=_learning_scope_for(tenant_id, corpus), learned_max_age_s=_learned_retention_s(),
        unscoped_fallback=_unscoped_fallback(_lc_strategies))


_TENANTS: dict[str, LibreChatTenant] = {}
_DEFAULT_TENANT_ID = os.getenv("CR_SHIM_MODEL_ID", "context-runtime")
_tenants_spec = os.getenv("CR_TENANTS", "").strip()
if _tenants_spec:
    _parsed = _parse_tenants_spec(_tenants_spec)
    for _tid, _cdir, _sspec in _parsed:
        _t = _make_tenant(_build_lc_retriever(_sspec, tenant_id=_tid), tenant_id=_tid, corpus=repr((_cdir, _sspec)))
        if _cdir and os.path.isdir(_cdir):
            try:
                _t.ingest(_cdir)   # single-corpus tenants index at startup; shards self-index
            except Exception:
                pass
        _TENANTS[_tid] = _t
    if _parsed:
        _DEFAULT_TENANT_ID = _parsed[0][0]
        librechat = _TENANTS[_DEFAULT_TENANT_ID]   # default tenant backs the legacy global + judge wiring + tests
if not _TENANTS:                                    # CR_TENANTS unset ⇒ legacy single tenant
    _TENANTS[_DEFAULT_TENANT_ID] = librechat


def _credential(request: Request) -> str | None:
    """The caller's credential: ``X-API-Key`` or an ``Authorization: Bearer`` token."""
    return credential_from_headers(request.headers)


def _allowed_tenant_ids(request: Request) -> set[str]:
    """Tenants this caller may use, from server-side config.

    CR_TENANT_KEYS="key1=tenantA,tenantB;key2=*" binds credentials to tenants. A caller
    without a bound credential only gets the default tenant, unless the deployment sets
    CR_ALLOW_ANONYMOUS_TENANTS=1 (open multi-tenant demo mode).
    """
    return allowed_tenants(_credential(request), parse_tenant_keys(os.getenv("CR_TENANT_KEYS", "")),
                           list(_TENANTS), _DEFAULT_TENANT_ID, env_flag("CR_ALLOW_ANONYMOUS_TENANTS"))


def _tenant_for(model_id: str | None, request: Request) -> LibreChatTenant:
    """Pick the tenant for a request. ``model`` only selects among tenants the caller's
    credential is bound to; an unknown model falls back to the default tenant; a known
    tenant the caller is not bound to is refused (403)."""
    allowed = _allowed_tenant_ids(request)
    wanted = (model_id or "").strip()
    if wanted in _TENANTS:
        if wanted not in allowed:
            raise HTTPException(403, "tenant not permitted for this credential")
        return _TENANTS[wanted]
    if _DEFAULT_TENANT_ID not in allowed:
        raise HTTPException(403, "tenant not permitted for this credential")
    return _TENANTS.get(_DEFAULT_TENANT_ID) or librechat


def _hits_json(hits) -> list[dict]:
    return [{"chunk_id": h.chunk_id, "filename": h.filename, "score": round(h.score, 4),
             "text": h.text[:600]} for h in hits]


class LcIngestReq(BaseModel):
    corpus: str | None = None   # allowlisted corpus identifier: a directory directly under CONTEXT_RUNTIME_CORPUS_ROOT
    path: str | None = None     # older clients: a path RELATIVE to CONTEXT_RUNTIME_CORPUS_ROOT (absolute paths are refused)
    model: str | None = None    # which corpus tenant to index into (default: the default tenant)


class LcRetrieveReq(BaseModel):
    request: str
    model: str | None = None   # which corpus tenant to route to (multi-corpus demos)


class LcJudgeReq(BaseModel):
    request: str
    score: float
    model: str | None = None
    decision_id: str | None = None   # the retrieval this judges (from /librechat/retrieve); else the latest for the text


@app.post("/librechat/ingest", dependencies=[Depends(require_api_key)])
def librechat_ingest(req: LcIngestReq, request: Request) -> dict:
    """Index a (pre-built, normalized) corpus directory into a tenant's retriever.

    Only directories inside the configured corpus root (``CONTEXT_RUNTIME_CORPUS_ROOT``) can be
    indexed, named by identifier. With no root configured ingestion is disabled (503)."""
    tenant = _tenant_for(req.model, request)
    try:
        directory = resolve_corpus_dir(req.corpus, req.path)
    except CorpusError as e:
        raise HTTPException(e.status, e.detail) from None
    return {"ingested": tenant.ingest(str(directory))}


@app.post("/librechat/retrieve")
def librechat_retrieve(req: LcRetrieveReq, request: Request) -> dict:
    """Plan + retrieve context for a request using the learned strategy (no judging yet)."""
    tenant = _tenant_for(req.model, request)
    ctx = tenant.retrieve(req.request)
    out = {"request": ctx.request, "strategy": ctx.strategy.key,
           "method": ctx.strategy.method, "final_k": ctx.strategy.final_k,
           "hits": _hits_json(ctx.hits), "context": ctx.context, "plan_id": ctx.plan.id,
           "suggestion": tenant.suggest(req.request)}
    # the id an outcome names (/librechat/judge, /librechat/feedback), where an outcome can be learned or recorded
    if not tenant.bandit.is_frozen or tenant.decision_log is not None:
        out["decision_id"] = ctx.decision_id
    return out


class LcCompareReq(BaseModel):
    request: str
    k: int = 5
    model: str | None = None   # the corpus the Query Board is inspecting (per selected chat model)


@app.post("/librechat/compare")
def librechat_compare(req: LcCompareReq, request: Request) -> dict:
    """Retrieval transparency: run every method (bm25/vector/hybrid/community/graph) side by
    side and report what the learned policy chose + served. Powers the LibreChat comparison
    panel that shows users WHY Context Runtime's answer is better than any single method."""
    return _tenant_for(req.model, request).compare(req.request, k=max(1, min(req.k, 10)))


@app.post("/librechat/explain")
def librechat_explain(req: LcCompareReq, request: Request) -> dict:
    """EXPLAIN (the DB EXPLAIN-ANALYZE analogue): why the runtime retrieved what it did — every
    candidate arm with its learned value + quality/cost decomposition, the per-method retrieval
    trace with calibrated P(relevant), what was served, the abstention decision, and how the reward
    is computed. Read-only, so inspecting never perturbs the learned policy."""
    return _tenant_for(req.model, request).explain(req.request, k=max(1, min(req.k, 10)))


@app.get("/librechat/image")
def librechat_image(chunk_id: str, request: Request, model: str | None = None):
    """Serve an indexed image by chunk_id so the LibreQB panel can render a thumbnail for
    cross-modal `image` hits. Only images the retriever has indexed are servable (no
    arbitrary file read)."""
    from fastapi.responses import FileResponse
    path = _tenant_for(model, request).image_path(chunk_id)
    if not path or not os.path.isfile(path):
        raise HTTPException(404, "image not found")
    return FileResponse(path)


@app.post("/librechat/judge", dependencies=[Depends(require_api_key)])
def librechat_judge(req: LcJudgeReq, request: Request) -> dict:
    """Close the loop: an external LLM judge posts the retrieval-quality score (0..1) for
    the last retrieve of this request; the policy learns which strategy the judge rewards."""
    tenant = _tenant_for(req.model, request)
    reward = tenant.record_judgment(req.request, max(0.0, min(1.0, req.score)), decision_id=req.decision_id)
    return {"reward": reward, "suggestion": tenant.suggest(req.request), "policy": tenant.policy()}


class LcFeedbackReq(BaseModel):
    request: str
    signal: str   # thumbs_up | kept | copied | regenerated | thumbs_down | edited | …
    model: str | None = None
    decision_id: str | None = None   # the retrieval this is about (from /librechat/retrieve); else the latest for the text


@app.post("/librechat/feedback", dependencies=[Depends(require_api_key)])
def librechat_feedback(req: LcFeedbackReq, request: Request) -> dict:
    """The app's NATIVE reward: map a user action (kept / regenerated / thumbs / …) to a
    retrieval-quality signal so the policy learns from REAL usage — no LLM in the loop.
    This is the primary online learning path; /librechat/judge is a cold-start bootstrap."""
    tenant = _tenant_for(req.model, request)
    reward = tenant.record_feedback(req.request, req.signal, decision_id=req.decision_id)
    return {"signal": req.signal, "reward": reward,
            "suggestion": tenant.suggest(req.request), "policy": tenant.policy()}


@app.post("/librechat/chat", dependencies=[Depends(require_api_key)])
def librechat_chat(req: LcRetrieveReq, request: Request) -> dict:
    """Self-contained loop: retrieve → (offline heuristic) judge → learn, in one call."""
    tenant = _tenant_for(req.model, request)
    ctx, score, reward = tenant.handle(req.request)
    return {"request": ctx.request, "strategy": ctx.strategy.key, "score": score, "reward": reward,
            "hits": _hits_json(ctx.hits), "context": ctx.context,
            "suggestion": tenant.suggest(req.request)}


def _tenant_learning_status(t: LibreChatTenant) -> dict:
    """One chat tenant's learned state, for /learning/status. ``loaded``/``quarantined`` are the bandit's (as before);
    ``learners`` has each learner's own, the quality ledger's and the calibration map's included. ``scope_ref`` is the
    learning scope the tenant reads now, and ``in_scope`` whether any learned state that chooses an arm holds an
    observation in it: a loaded file can hold only other scopes (for example evidence learned before a calibration map was
    approved, which changes the reward definition and so the scope). ``fallback_strategy`` is served, while frozen, for a
    context with no evidence."""
    # the one rule for an observation (a count of at least 1)
    from ..learning.ledger import is_observed

    scope = t.learning_scope()
    ref = scope.ref if scope is not None else None
    ql = t.quality_ledger
    prefix = f"{ref}|" if ref else ""
    keys = {s.key for s in t.strategies}                 # evidence counts only for arms the tenant declares now
    in_scope = t.bandit.has_evidence(prefix) or bool(
        t.quality_routing and ql is not None and any(c.startswith(prefix) and any(is_observed(r[0]) for k, r in rows.items() if k in keys)
                                                     for c, rows in ql.to_dict().items()))
    return {"loaded": bool(getattr(t.bandit, "loaded", False)), "quarantined": getattr(t.bandit, "quarantined", None),
            "fixed_strategy": t.fixed_strategy.key if t.fixed_strategy is not None else None,
            "fallback_strategy": t.unscoped_fallback.key if t.unscoped_fallback is not None else None,
            "scope_ref": ref, "in_scope": in_scope,
            "learners": {
                "bandit": {"loaded": bool(getattr(t.bandit, "loaded", False)),
                           "quarantined": getattr(t.bandit, "quarantined", None)},
                "quality_ledger": (None if ql is None else
                                   {"loaded": bool(getattr(ql, "loaded", False)), "quarantined": getattr(ql, "quarantined", None),
                                    "chooses": bool(t.quality_routing)}),
                "calibration": {"loaded": t.calibration is not None}}}


@app.get("/learning/status")
def learning_status() -> dict:
    """What learned state this service uses: the learning mode, each chat tenant's state (loaded, quarantined, or the fixed
    default served), and every learned-state file it found and quarantined (not loaded, left in place, never written over),
    with the reason and a count. Admin only: it names files in the state directory."""
    from ..learning.state import quarantined
    files = quarantined()
    frozen, why = _learning_mode()
    tenants = {tid: _tenant_learning_status(t) for tid, t in _TENANTS.items()}
    return {"learning_frozen": frozen, "learning_mode": "frozen" if frozen else "learning", "learning_mode_reason": why,
            "frozen_policy": os.getenv("CR_FROZEN_POLICY", "").strip().lower() or "default",
            "quarantined": len(files), "quarantined_files": files, "tenants": tenants}


@app.get("/librechat/policy")
def librechat_policy(request: Request, model: str | None = None) -> dict:
    """The retrieval strategy a tenant has learned per request-type."""
    return {"policy": _tenant_for(model, request).policy()}


# ──────────────────────────── OpenAI-compatible shim (LibreChat bridge) ────────────────────────────
# LibreChat (and any OpenAI-compatible client) points a custom endpoint at /v1 here.
# Every chat turn: Context Runtime plans + retrieves context for the user's message
# (its learned strategy), injects it, forwards to an upstream model (or answers from the
# context), then, when learning is on, judges retrieval quality and learns. With learning frozen
# it learns nothing (CR_DECISION_LOG=1 adds evaluation records only). Config via env:
#   CR_UPSTREAM_BASE_URL / CR_UPSTREAM_API_KEY / CR_UPSTREAM_MODEL  (OpenAI-compatible upstream)
import contextlib  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import time as _time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from fastapi.responses import StreamingResponse  # noqa: E402

from ..integrations.librechat import heuristic_judge as _heuristic_judge  # noqa: E402
from ..integrations.librechat import reward_from_judgment as _reward_from_judgment  # noqa: E402

# Learning (feedback inference + the possibly-LLM judge + the bandit update/persist) runs
# OFF the response path on this small pool, so the user never waits on a second upstream
# round-trip or a policy fsync. The tenant/bandit are lock-guarded, so concurrent learning
# from this pool + the next request is safe.
_LEARN_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cr-learn")
_shim_seen_lock = threading.Lock()
_pending_learn: set = set()   # in-flight learning futures (for drain / graceful shutdown)


def _submit_learn(fn, *args) -> None:
    """Queue learning work. It runs with the learning authorization of the request that queued it: a pool thread does
    not inherit the request's context, so the decision is captured here and applied around the job."""
    from ..integrations.bandit import request_learning, request_may_learn
    allowed = request_may_learn()

    def job():
        with request_learning(allowed):
            return fn(*args)
    fut = _LEARN_POOL.submit(job)
    _pending_learn.add(fut)
    fut.add_done_callback(_pending_learn.discard)


def _drain_learning(timeout: float = 5.0) -> None:
    """Block until in-flight learning completes — for tests and graceful shutdown."""
    import concurrent.futures
    concurrent.futures.wait(list(_pending_learn), timeout=timeout)


def _nullctx():
    return contextlib.nullcontext()

_UPSTREAM_BASE = os.getenv("CR_UPSTREAM_BASE_URL", "").rstrip("/")
_UPSTREAM_KEY = os.getenv("CR_UPSTREAM_API_KEY", "")
_UPSTREAM_MODEL = os.getenv("CR_UPSTREAM_MODEL", "")
_SHIM_MODEL_ID = os.getenv("CR_SHIM_MODEL_ID", "context-runtime")


def _build_judge_model():
    """A ModelPlugin for the LLM judges. Prefers a DEDICATED judge endpoint — CR_JUDGE_BASE_URL,
    e.g. Grok 4.5 on https://api.x.ai/v1 — a strong but cheap judge kept SEPARATE from the chat model
    (the chat model shouldn't grade its own retrieval, and Grok 4.5 is ~5x cheaper than GPT-5.5). Falls
    back to the chat upstream if no dedicated judge is set. None if neither → the heuristic judge stays."""
    jbase = os.getenv("CR_JUDGE_BASE_URL", "").rstrip("/")
    if jbase:                                    # dedicated judge (default: Grok 4.5)
        base, model, key = jbase, os.getenv("CR_JUDGE_MODEL", "grok-4.5"), os.getenv("CR_JUDGE_API_KEY", "")
    elif _UPSTREAM_BASE:                          # else reuse the chat upstream as judge
        base = _UPSTREAM_BASE
        model = os.getenv("CR_JUDGE_MODEL") or _UPSTREAM_MODEL or _SHIM_MODEL_ID
        key = _UPSTREAM_KEY
    else:
        return None
    try:
        from ..adapters.model_openai import OpenAICompatibleModel  # xAI is OpenAI-compatible; no litellm dep
        from ..adapters.model_litellm import Tier
        return OpenAICompatibleModel([Tier(name="judge", model=model, base_url=base, api_key=key or "sk-noauth")],
                                     default_tier="judge")
    except Exception:
        return None


# Opt-in LLM judges (CR_LLM_JUDGE=1): a per-query judge for the reward + a per-passage
# judge for calibration labels. Both fall back to the heuristic if the model won't build.
if _flag("CR_LLM_JUDGE"):
    _jm = _build_judge_model()
    if _jm is not None:
        from ..integrations.librechat import llm_judge as _mk_llm_judge
        from ..integrations.librechat import llm_passage_judge as _mk_passage_judge
        _lj, _pj = _mk_llm_judge(_jm), _mk_passage_judge(_jm)
        for _t in _TENANTS.values():   # every corpus tenant shares the dedicated judge
            _t.judge = _lj
            _t.passage_judge = _pj


class ChatMessage(BaseModel):
    role: str
    content: str = ""


class ChatCompletionReq(BaseModel):
    model: str = _SHIM_MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


@app.get("/v1/models")
def v1_models(request: Request) -> dict:
    """OpenAI-compatible model list — LibreChat populates its model dropdown from this. One entry
    per corpus tenant (finance / medical / mixed …), so each selectable model is a scoped corpus."""
    created = int(_time.time())
    return {"object": "list", "data": [
        {"id": tid, "object": "model", "created": created, "owned_by": "context-runtime"}
        for tid in _TENANTS if tid in _allowed_tenant_ids(request)]}


def _forward_to_upstream(messages: list[dict], req: ChatCompletionReq) -> tuple[str, dict, str]:
    """Forward the augmented messages to an OpenAI-compatible upstream. Returns
    (answer, usage, model_name). Falls back to a grounded extractive answer offline."""
    if not _UPSTREAM_BASE:
        # offline / no upstream: answer straight from the retrieved context (grounded stub)
        ctx_preamble = next((m["content"] for m in messages if m["role"] == "system"), "")
        body = ctx_preamble.split("RETRIEVED CONTEXT:", 1)[-1].strip()
        answer = ("Based on the retrieved context:\n\n" + body[:1200]) if body else \
                 "No relevant context was retrieved for this request."
        return answer, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, (req.model or _SHIM_MODEL_ID)
    payload = {"model": _UPSTREAM_MODEL or _SHIM_MODEL_ID, "messages": messages, "stream": False}
    # Reasoning upstreams (e.g. kimi-k2.6) need a temperature the model accepts and enough
    # max_tokens to finish reasoning AND write the answer — LibreChat's own params are often
    # too small (→ empty content). Enforce a configurable floor + optional temperature.
    floor = int(os.getenv("CR_UPSTREAM_MAX_TOKENS", "2048"))
    payload["max_tokens"] = max(req.max_tokens or 0, floor)
    temp_override = os.getenv("CR_UPSTREAM_TEMPERATURE")
    if temp_override:
        payload["temperature"] = float(temp_override)
    elif req.temperature is not None:
        payload["temperature"] = req.temperature
    headers = {"Authorization": f"Bearer {_UPSTREAM_KEY}"} if _UPSTREAM_KEY else {}
    with httpx.Client(timeout=90) as client:
        r = client.post(f"{_UPSTREAM_BASE}/chat/completions", json=payload, headers=headers)
        r.raise_for_status()
        data = r.json()
    answer = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
    return answer, data.get("usage", {}), data.get("model", _UPSTREAM_MODEL or _SHIM_MODEL_ID)


# Recent conversation signatures — an identical conversation re-sent means the user hit
# "regenerate" (the last answer was unsatisfactory). Bounded to avoid unbounded growth.
_shim_seen: dict[int, bool] = {}


def _infer_feedback(tenant, req: "ChatCompletionReq", request_text: str, current: str | None = None) -> None:
    """Turn LibreChat's real behaviour into the app's NATIVE reward — no UI patch needed:
      • the user asked a NEW question after a prior answer → that prior turn was KEPT;
      • the exact conversation was re-sent (Regenerate) → that answer was REGENERATED.
    These implicit signals are the primary learning path (the LLM judge is only a bootstrap)."""
    user_msgs = [m for m in req.messages if m.role == "user"]
    assistant_msgs = [m for m in req.messages if m.role == "assistant"]
    if len(user_msgs) >= 2 and assistant_msgs:            # a completed prior turn the user moved on from
        prior = user_msgs[-2].content
        if prior and prior != request_text:
            tenant.record_feedback(prior, "kept")
    key = hash((req.model or "", tuple((m.role, m.content) for m in req.messages)))
    with _shim_seen_lock:                                 # runs on the learn pool → guard the dict
        regenerated = _shim_seen.get(key)
        if len(_shim_seen) > 512:
            _shim_seen.clear()
        _shim_seen[key] = True
    if regenerated:                                       # identical conversation re-sent → Regenerate
        # the answer being regenerated is the one served BEFORE this turn's retrieval (``current``), not this turn's
        tenant.record_feedback(request_text, "regenerated", before=current)


def _learn_in_background(tenant, req: ChatCompletionReq, request_text: str, ctx) -> None:
    """The learning half of a chat turn — off the response path. Infers implicit feedback,
    runs the (possibly LLM) judge, and records the reward (bandit update + persist). For a caller that may not learn it
    learns nothing, and neither does any request while learning is frozen (CR_LEARNING_FROZEN=1): with evaluation records
    on, the outcome is still recorded; without them there is nothing to do, and no judge model is called."""
    if tenant.bandit.is_frozen and tenant.decision_log is None:
        return
    try:
        _infer_feedback(tenant, req, request_text, ctx.decision_id)   # native implicit reward (primary)
        tenant.annotate_relevance(request_text, ctx.hits)        # per-passage calibration labels (opt-in)
        score = tenant.judge(request_text, ctx.context, ctx.hits)
        tenant.record_judgment(request_text, score, decision_id=ctx.decision_id)
    except Exception:
        pass   # learning must never affect the served response


def _chat_core(req: ChatCompletionReq, request: Request) -> dict:
    """One chat turn: retrieve → augment → answer (any learning runs afterwards, off the response path).
    Routes to the corpus tenant named by req.model (finance / medical / mixed)."""
    tenant = _tenant_for(req.model, request)
    user_msgs = [m for m in req.messages if m.role == "user"]
    request_text = user_msgs[-1].content if user_msgs else ""
    # Count this turn as in-flight so the load-aware sizer/bandit see current concurrency.
    tracker = _load_meter.track() if _load_meter is not None else _nullctx()
    with tracker:
        ctx = tenant.retrieve(request_text)                      # learned retrieval strategy
        if ctx.abstain:
            # Best passage's calibrated P(relevant) is below the floor — answering would be
            # ungrounded. Say so instead of burning an upstream call, and still learn.
            answer = ("I don't have enough relevant context to answer that reliably. "
                      "Try rephrasing or adding detail.")
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            model_name = req.model or _SHIM_MODEL_ID
        else:
            system = CHAT_SYSTEM_PROMPT.format(context=ctx.context[:6000])
            fwd = [{"role": "system", "content": system}] + [m.model_dump() for m in req.messages]
            answer, usage, model_name = _forward_to_upstream(fwd, req)
    # Fast, pure display metadata (heuristic judge — no LLM round-trip, no I/O); the real
    # judge + bandit update run on the learn pool so they never add to response latency.
    score = _heuristic_judge(request_text, ctx.context, ctx.hits)
    rel = (sum(ctx.probs) / len(ctx.probs)) if ctx.probs else None
    reward = _reward_from_judgment(score, ctx.strategy, tenant.strategies,
                                   rel_signal=rel, beta=tenant.reward_beta)
    _submit_learn(_learn_in_background, tenant, req, request_text, ctx)
    return {
        "id": f"chatcmpl-{ctx.plan.id}", "object": "chat.completion", "created": int(_time.time()),
        "model": model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "context_runtime": {
            "strategy": ctx.strategy.key, "retrieval_score": round(score, 4), "reward": reward,
            "citations": [h.chunk_id for h in ctx.hits], "suggestion": tenant.suggest(request_text),
            "confidence": round(ctx.max_p_rel, 4), "abstained": ctx.abstain,
        },
    }


@app.post("/v1/chat/completions")
def v1_chat_completions(req: ChatCompletionReq, request: Request):
    """OpenAI-compatible chat completions — the LibreChat entry point."""
    result = _chat_core(req, request)
    if not req.stream:
        return result
    # minimal SSE stream: one content delta + the final stop, OpenAI delta format.
    def _sse():
        content = result["choices"][0]["message"]["content"]
        base = {"id": result["id"], "object": "chat.completion.chunk", "created": result["created"],
                "model": result["model"]}
        first = {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                                      "finish_reason": None}]}
        yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
        last = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "context_runtime": result["context_runtime"]}
        yield f"data: {json.dumps(last, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(_sse(), media_type="text/event-stream")
