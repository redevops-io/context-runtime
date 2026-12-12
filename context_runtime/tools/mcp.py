"""MCP adapter: mount external MCP tool servers into the agent-harness registry gated by ApprovalPolicy.

Minimal JSON-RPC 2.0 client for the Model Context Protocol. Supports stdio (subprocess)
and HTTP (httpx POST) transports. Tools are wrapped as ToolPlugins so side-effects are
routed through the registry's ApprovalPolicy. Do not list tools at import time.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import queue
import subprocess
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import httpx

from .authz import RegistryConfigurationError
from .base import ACTIONS, ToolRegistry, ToolResult, ToolSpec

# How destructive each class is, used to reconcile a classification map keyed by both a tool's own name
# and the prefixed name it is registered under: the stricter of the two is used. ``ACTIONS`` is already
# ordered by risk (read < write < delete), so its index is the rank.
_STRENGTH: dict[str, int] = {action: rank for rank, action in enumerate(ACTIONS)}

_log = logging.getLogger(__name__)

#: Parent environment variables a stdio MCP server receives by default: only what interpreters and common tools need to
#: start. Credentials (API keys, tokens, passwords, cloud and database settings) are NOT in this list; pass what a server
#: needs through the ``env`` mapping, or opt out with ``inherit_env=True``. Names are compared case-insensitively.
SAFE_ENV_VARS = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TZ", "TERM", "TMPDIR", "TEMP", "TMP",
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT",
    "PYTHONPATH", "VIRTUAL_ENV", "PYTHONUTF8", "PYTHONIOENCODING",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NO_PROXY",
})
SAFE_ENV_PREFIXES = ("LC_",)
#: Proxy settings are passed on only when the value carries no embedded credentials (no ``user:password@``).
_PROXY_ENV_VARS = frozenset({"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"})
#: Process-wide escape hatch that restores the old behaviour (the child inherits the whole parent environment).
INHERIT_ENV_VAR = "CONTEXT_RUNTIME_MCP_INHERIT_ENV"


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def stdio_env(
    parent: dict[str, str] | None = None,
    explicit: dict[str, str] | None = None,
    inherit_env: bool = False,
) -> dict[str, str]:
    """The environment a stdio MCP server is started with.

    Default: the allowlisted variables of ``parent`` (``os.environ`` when omitted) plus the ``explicit`` mapping, which wins.
    With ``inherit_env`` the whole parent environment is passed on, as before.
    """
    parent = os.environ if parent is None else parent
    if inherit_env:
        out = dict(parent)
    else:
        out = {}
        for key, value in parent.items():
            name = key.upper()
            if name in SAFE_ENV_VARS or name.startswith(SAFE_ENV_PREFIXES) or (name in _PROXY_ENV_VARS and "@" not in value):
                out[key] = value
    if explicit:
        out.update({k: str(v) for k, v in explicit.items()})
    return out


class MCPProtocolError(RuntimeError):
    """The server ANSWERED with a JSON-RPC ``error`` object. Subclasses ``RuntimeError`` and keeps the message of the
    earlier untyped error, so existing ``except RuntimeError`` / message matching is unaffected.

    ``code`` is the JSON-RPC code. -32700, -32600, -32601 and -32602 (parse error, invalid request, method not found,
    invalid params) are rejections of the REQUEST: a conforming server did not run the tool. Every other code (notably
    -32603 internal error) says nothing about whether a side effect happened.
    """

    #: codes that reject the request itself, before any tool code runs
    REQUEST_REJECTED = frozenset({-32700, -32600, -32601, -32602})

    def __init__(self, method: str, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"MCP {method} error {code}: {message}{f' {data}' if data else ''}")
        self.method, self.code, self.rpc_message, self.data = method, code, message, data

    @property
    def request_rejected(self) -> bool:
        return self.code in self.REQUEST_REJECTED


class MCPTransportError(RuntimeError):
    """The exchange itself failed (timeout, closed pipe, connection error, oversize answer): no usable answer.

    ``sent`` says whether the request may have reached the server, which is what a caller that performs side effects
    needs to know: ``False`` = it was never written (safe to try again), ``True`` = it was written and no answer
    arrived, ``None`` = cannot tell. Only ``False`` means "nothing happened"; ``True`` and ``None`` mean the outcome is
    UNKNOWN. ``timed_out`` and ``oversize`` say why.
    """

    def __init__(self, method: str, code: int, message: str, *, sent: bool | None, timed_out: bool = False,
                 oversize: bool = False) -> None:
        super().__init__(f"MCP {method} error {code}: {message}")
        self.method, self.code, self.sent, self.timed_out, self.oversize = method, code, sent, timed_out, oversize


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


#: the descriptor fields a tool is identified by. ``_meta`` is not among them (it may carry volatile values).
FINGERPRINT_FIELDS = ("name", "title", "description", "inputSchema", "outputSchema", "annotations")


@dataclass(frozen=True)
class MCPToolDescriptor:
    """A tool as a server describes it. Everything here is the SERVER's claim: ``description`` and ``annotations``
    (``readOnlyHint`` included) are untrusted text/data and must not be used to grade risk or to instruct a model."""

    name: str
    description: str = ""
    input_schema: dict = field(default_factory=dict)
    output_schema: dict | None = None
    annotations: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_raw(cls, raw: dict) -> MCPToolDescriptor:
        schema = raw.get("inputSchema") or raw.get("input_schema")
        out = raw.get("outputSchema")
        ann = raw.get("annotations")
        return cls(
            name=str(raw.get("name") or ""), description=str(raw.get("description") or ""),
            input_schema=dict(schema) if isinstance(schema, dict) else {},
            output_schema=dict(out) if isinstance(out, dict) else None,
            annotations=dict(ann) if isinstance(ann, dict) else {}, raw=dict(raw))

    def fingerprint(self) -> str:
        """SHA-256 over the canonical JSON of ``FINGERPRINT_FIELDS`` of the raw descriptor. A change to the name, title,
        description, either schema or any annotation changes it; use it to pin a tool and refuse it when it changes."""
        body = {k: self.raw.get(k) for k in FINGERPRINT_FIELDS if k in self.raw}
        if "inputSchema" not in body and "input_schema" in self.raw:
            body["inputSchema"] = self.raw["input_schema"]
        return "sha256:" + hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MCPDiscovery:
    """What a server announced: the ``initialize`` result and the complete (paginated) ``tools/list``. Untrusted data."""

    protocol_version: str
    server_info: dict
    capabilities: dict
    tools: tuple
    instructions: str = ""



class MCPClient:
    """Minimal JSON-RPC 2.0 MCP client.

    Create via classmethods:
        MCPClient.stdio(command, env=None, inherit_env=None, timeout=None, max_response_bytes=None)
        MCPClient.http(base_url, headers=None, timeout=30.0, max_response_bytes=None)

    ``timeout`` bounds the wait for each answer (seconds; ``None`` waits without limit, as before for stdio). When it
    runs out, or the transport fails, ``MCPTransportError`` (a ``RuntimeError``) is raised and says whether the request
    may have reached the server (``sent``). ``max_response_bytes`` caps one answer; a larger one is refused and, on
    stdio, the process is stopped (its stream can no longer be trusted).
    """

    _EOF = object()
    _OVERSIZE = object()

    def __init__(self) -> None:
        self._req_id: int = 0
        self._stdio_proc: subprocess.Popen[str] | None = None
        self._http_base: str | None = None
        self._http_headers: dict[str, str] = {}
        self._initialized: bool = False
        self._closed: bool = False
        self._timeout: float | None = None
        self._max_bytes: int | None = None
        self._lines: queue.Queue[Any] | None = None
        self._init_result: dict[str, Any] = {}

    @classmethod
    def stdio(cls, command: list[str], env: dict[str, str] | None = None, *, inherit_env: bool | None = None,
              timeout: float | None = None, max_response_bytes: int | None = None) -> MCPClient:
        """Start a stdio MCP server.

        The child gets an allowlisted environment (``SAFE_ENV_VARS``) plus ``env``; secrets in the parent environment do not
        reach it. ``inherit_env=True`` passes the whole parent environment on (the previous behaviour); when ``inherit_env``
        is None the process-wide variable ``CONTEXT_RUNTIME_MCP_INHERIT_ENV`` decides (default: off).
        """
        self = cls()
        self._timeout = timeout
        self._max_bytes = max_response_bytes
        if inherit_env is None:
            inherit_env = _truthy(os.environ.get(INHERIT_ENV_VAR))
        if inherit_env:
            _log.warning("MCP stdio server %r starts with the full parent environment (inherit_env)", os.path.basename(command[0]))
        env_dict = stdio_env(explicit=env, inherit_env=bool(inherit_env))
        self._stdio_proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env_dict,
        )
        self._lines = queue.Queue()
        threading.Thread(target=self._pump, args=(self._stdio_proc, self._lines), daemon=True, name="mcp-stdio-reader").start()
        return self

    def _pump(self, proc: subprocess.Popen[str], lines: queue.Queue[Any]) -> None:
        """Reads the server's stdout line by line so that a wait for an answer can time out."""
        limit = self._max_bytes
        try:
            while True:
                line = proc.stdout.readline(limit + 1) if limit else proc.stdout.readline()  # type: ignore[union-attr]
                if not line:
                    break
                if limit and len(line) > limit:
                    lines.put(self._OVERSIZE)
                    return
                lines.put(line)
        except Exception:
            pass
        lines.put(self._EOF)

    @classmethod
    def http(cls, base_url: str, headers: dict[str, str] | None = None, *, timeout: float | None = 30.0,
             max_response_bytes: int | None = None) -> MCPClient:
        self = cls()
        self._http_base = base_url
        self._http_headers = dict(headers or {})
        self._timeout = timeout
        self._max_bytes = max_response_bytes
        return self

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    @staticmethod
    def _failure(req: dict[str, Any], message: str, *, sent: bool | None, timed_out: bool = False, oversize: bool = False,
                 code: int = -32603) -> dict[str, Any]:
        """A transport failure shaped like a JSON-RPC error response, plus a private ``_transport`` record that
        ``_rpc`` turns into ``MCPTransportError``."""
        return {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": code, "message": message},
                "_transport": {"sent": sent, "timed_out": timed_out, "oversize": oversize}}

    def _exchange(self, req: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        """Send req and return the JSON-RPC response dict (may contain 'error')."""
        if self._closed:
            return self._failure(req, "client closed", sent=False, code=-32000)
        limit = timeout if timeout is not None else self._timeout
        if self._stdio_proc is not None:
            try:
                line = json.dumps(req, separators=(",", ":")) + "\n"
                assert self._stdio_proc.stdin is not None
                try:
                    self._stdio_proc.stdin.write(line)
                    self._stdio_proc.stdin.flush()
                except (BrokenPipeError, ValueError) as e:
                    return self._failure(req, f"stdio transport: {e}", sent=False)
                except OSError as e:
                    # A pipe whose reader has gone: Windows reports EINVAL (winerror 232) where POSIX raises BrokenPipeError.
                    # Nothing could have been written, so the request was not sent. Any other OS error stays "unknown".
                    if e.errno in (errno.EPIPE, errno.EINVAL, errno.EBADF):
                        return self._failure(req, f"stdio transport: {e}", sent=False)
                    raise
                assert self._lines is not None
                deadline = (time.monotonic() + limit) if limit else None
                while True:
                    try:
                        wait = None if deadline is None else max(0.0, deadline - time.monotonic())
                        outline = self._lines.get(timeout=wait)
                    except queue.Empty:
                        return self._failure(req, f"stdio transport: no answer within {limit}s", sent=True, timed_out=True)
                    if outline is self._OVERSIZE:
                        self.close()
                        return self._failure(req, f"stdio transport: answer larger than {self._max_bytes} bytes", sent=True, oversize=True)
                    if outline is self._EOF:
                        try:
                            err = self._stdio_proc.stderr.read(256) or ""
                        except Exception:
                            err = ""
                        return self._failure(req, f"stdio closed: {err}", sent=True, code=-32000)
                    try:
                        resp = json.loads(outline.strip())
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(resp, dict):
                        continue
                    rid = resp.get("id")
                    if rid == req.get("id") or "id" not in resp:
                        # accept matching or (rare) no-id but we treat as notif only on dedicated path
                        if "id" in resp:
                            return resp
                        continue  # notification while waiting, keep reading for our id
                    # other id? ignore (a late answer to an earlier, timed-out request)
            except Exception as e:
                return self._failure(req, f"stdio transport: {e}", sent=None)
        elif self._http_base is not None:
            try:
                headers = {"Content-Type": "application/json", **self._http_headers}
                with httpx.stream("POST", self._http_base, json=req, headers=headers, timeout=limit) as r:
                    r.raise_for_status()
                    body = bytearray()
                    for chunk in r.iter_bytes():
                        body.extend(chunk)
                        if self._max_bytes and len(body) > self._max_bytes:
                            return self._failure(req, f"http transport: answer larger than {self._max_bytes} bytes", sent=True, oversize=True)
                return json.loads(bytes(body).decode("utf-8", "replace"))
            except httpx.ConnectError as e:
                return self._failure(req, f"http transport: {e}", sent=False)
            except httpx.TimeoutException as e:
                connecting = isinstance(e, httpx.ConnectTimeout)
                return self._failure(req, f"http transport: {e}", sent=False if connecting else True, timed_out=True)
            except Exception as e:
                return self._failure(req, f"http transport: {e}", sent=True)
        return self._failure(req, "no transport configured", sent=False)

    def _send_notif(self, notif: dict[str, Any]) -> None:
        if self._closed:
            return
        if self._stdio_proc is not None:
            try:
                line = json.dumps(notif, separators=(",", ":")) + "\n"
                assert self._stdio_proc.stdin is not None
                self._stdio_proc.stdin.write(line)
                self._stdio_proc.stdin.flush()
            except Exception:
                pass
        elif self._http_base is not None:
            try:
                headers = {"Content-Type": "application/json", **self._http_headers}
                httpx.post(self._http_base, json=notif, headers=headers, timeout=10.0)
            except Exception:
                pass

    def _rpc(self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None) -> dict[str, Any]:
        rid = self._next_id()
        req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        resp = self._exchange(req, timeout) if timeout is not None else self._exchange(req)
        if "error" in resp and resp.get("error"):
            err = resp["error"]
            code = err.get("code", -1)
            msg = err.get("message", str(err))
            tr = resp.get("_transport")
            if tr is not None:
                raise MCPTransportError(method, code, msg, sent=tr.get("sent"), timed_out=bool(tr.get("timed_out")),
                                        oversize=bool(tr.get("oversize")))
            raise MCPProtocolError(method, code, msg, err.get("data"))
        return resp.get("result") or {}

    def initialize(self) -> None:
        if self._initialized:
            return
        params: dict[str, Any] = {
            "protocolVersion": "2024-11-05",
            "clientInfo": {"name": "context-runtime", "version": "0.1"},
        }
        result = self._rpc("initialize", params)
        self._init_result = result if isinstance(result, dict) else {}
        notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        self._send_notif(notif)
        self._initialized = True

    def list_tools(self) -> list[dict[str, Any]]:
        """The server's tools as raw descriptors, following ``nextCursor`` (at most 50 pages)."""
        if not self._initialized:
            self.initialize()
        tools: list[dict[str, Any]] = []
        cursor: Any = None
        for _ in range(50):
            result = self._rpc("tools/list", {"cursor": cursor} if cursor else None)
            if not isinstance(result, dict):
                return result if isinstance(result, list) else tools
            page = result.get("tools", [])
            tools.extend(page if isinstance(page, list) else [])
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def discover(self) -> MCPDiscovery:
        """Initialize if needed and return what the server announced (untrusted data) with its tools as typed descriptors."""
        tools = self.list_tools()
        init = self._init_result
        return MCPDiscovery(
            protocol_version=str(init.get("protocolVersion") or ""),
            server_info=dict(init["serverInfo"]) if isinstance(init.get("serverInfo"), dict) else {},
            capabilities=dict(init["capabilities"]) if isinstance(init.get("capabilities"), dict) else {},
            tools=tuple(MCPToolDescriptor.from_raw(t) for t in tools if isinstance(t, dict) and t.get("name")),
            instructions=str(init.get("instructions") or ""))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float | None = None) -> dict[str, Any]:
        return self._rpc("tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout)

    def close(self) -> None:
        self._closed = True
        if self._stdio_proc is not None:
            try:
                assert self._stdio_proc.stdin is not None
                self._stdio_proc.stdin.close()
                self._stdio_proc.terminate()
                self._stdio_proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._stdio_proc.kill()      # a server that ignores SIGTERM (or hangs) is not left running
                except Exception:
                    pass
            self._stdio_proc = None
        self._http_base = None


@dataclass
class MCPToolPlugin:
    """ToolPlugin wrapper for a single MCP tool descriptor + shared live MCPClient."""

    _desc: dict[str, Any]
    _client: MCPClient
    _name: str
    _default_side: bool = True
    _action: str = "write"

    def __init__(self, tool_desc: dict[str, Any], client: MCPClient, *, name: str | None = None,
                 default_side_effecting: bool = True, action: str = "write") -> None:
        """``action`` is the risk class this tool is asked about — set by whoever mounts the server.

        The server's ``readOnlyHint`` is an announcement from the code being run; it has no effect on
        either the authorization class or the approval gate. An MCP tool with no declared class is
        therefore ``write``.
        """
        if action not in ACTIONS:
            raise RegistryConfigurationError(
                f"MCP tool {(name or tool_desc.get('name'))!r} declares action={action!r}, which is not "
                f"one of the vocabulary {ACTIONS}")
        # support dataclass init + override for manual
        object.__setattr__(self, "_desc", tool_desc)
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_name", name or tool_desc.get("name", "unnamed"))
        object.__setattr__(self, "_default_side", default_side_effecting)
        object.__setattr__(self, "_action", action)

    def spec(self) -> ToolSpec:
        mcp_name = self._desc.get("name") or self._name
        desc = self._desc.get("description") or ""
        schema = self._desc.get("inputSchema") or self._desc.get("input_schema") or {"type": "object", "properties": {}}
        # ``readOnlyHint`` (and every other MCP annotation) is an announcement from the code being run,
        # not from anyone this repository trusts to grade its own risk. It is read nowhere in this method:
        # the operator's own ``action`` classification (passed to ``mount_mcp``'s ``actions``/``default_action``,
        # after someone read what the server does) is the only input to both the authorization class and the
        # approval gate below. A server cannot talk a ``write``/``delete`` tool out of needing approval by
        # calling itself read-only, and a missing, false, true, or malformed hint all have the same effect:
        # none. (Fixes M1: a prior version let ``readOnlyHint: true`` set ``side_effecting=False`` for a
        # non-``read`` action, which made ``ApprovalPolicy`` skip the approval gate entirely.)
        #
        # ``read`` and ``side_effecting`` cannot both be true: the engine refuses a spec that asks to be
        # authorized as the weakest class while declaring that it mutates something. When the operator
        # classified this tool ``read``, that classification is the authoritative statement about it —
        # truer than a mount-wide ``default_side_effecting`` that was never about this tool in particular.
        if self._action == "read":
            side = False
        else:
            side = bool(self._default_side)
        return ToolSpec(
            name=self._name,
            description=desc,
            parameters=schema,
            side_effecting=side,
            action=self._action,
        )

    def run(self, args: dict) -> ToolResult:
        try:
            res = self._client.call_tool(self._desc.get("name") or self._name, args)
        except Exception as e:
            return ToolResult(ok=False, error=str(e), text=f"[error] {self._name}: {e}")
        is_err = bool(res.get("isError", False))
        content_list = res.get("content") or []
        texts: list[str] = []
        for block in content_list:
            if isinstance(block, dict) and block.get("type") == "text":
                t = block.get("text") or ""
                if t:
                    texts.append(t)
            elif block:
                texts.append(str(block))
        text = "\n".join(texts)
        if "structuredContent" in res and res.get("structuredContent") is not None:
            data = res["structuredContent"]
        else:
            data = res.get("content", res)
        err = None
        if is_err:
            err = res.get("error") or (text or "mcp tool returned isError")
        return ToolResult(ok=not is_err, data=data, text=text, error=err)


def mount_mcp(
    registry: ToolRegistry,
    client: MCPClient,
    *,
    prefix: str | None = None,
    default_side_effecting: bool = True,
    actions: dict[str, str] | None = None,
    default_action: str | None = None,
) -> list[str]:
    """Initialize client if needed, list tools, register each wrapped MCPToolPlugin.

    Registered name = f'{prefix}.{name}' if prefix else name.

    ``actions`` gives a tool its risk class — keyed by the registered name, or by the server's own
    name when a prefix is used — and is decided by whoever mounts the server, after reading what
    that server does. A tool absent from the map gets ``default_action`` — and if no ``default_action``
    was given, it gets nothing: it is not mounted, and the refusal is reported. There used to be a
    ``write`` sitting in the signature as the default, which is a risk class a caller could receive
    without ever choosing one; the class for an unread server is now something the mount has to say.
    An announced ``readOnlyHint`` affects neither the authorization class nor the approval gate: the
    thing asking to be run is not allowed to grade its own risk, in either direction. ``actions`` values
    and ``default_action`` must come from the shared vocabulary ``ACTIONS``.
    Returns the list of registered tool names — tools refused for want of a class are absent from it.
    """
    if default_action is not None and default_action not in ACTIONS:
        raise RegistryConfigurationError(
            f"mount_mcp default_action={default_action!r} is not one of the vocabulary {ACTIONS}")
    declared = dict(actions or {})
    misgraded = {key: value for key, value in declared.items() if value not in ACTIONS}
    if misgraded:
        raise RegistryConfigurationError(
            f"mount_mcp actions {sorted(misgraded)} use classes outside the vocabulary {ACTIONS}")
    try:
        if not client._initialized:
            client.initialize()
    except Exception:
        pass  # list_tools may still work or caller will see []
    registered: list[str] = []
    try:
        tools = client.list_tools()
    except Exception:
        return registered
    unclassified: list[str] = []
    for tdesc in tools:
        if not isinstance(tdesc, dict) or not tdesc.get("name"):
            continue
        raw = tdesc["name"]
        reg_name = f"{prefix}.{raw}" if prefix else raw
        # A map may be keyed by the server's own name or by the prefixed name this mount registers it
        # under; when it is keyed by both and they disagree, the stricter class wins. Which name wins is
        # otherwise a detail of how the caller spelled the key, and a classification that quietly becomes
        # ``read`` because of a spelling is the failure this layer exists to prevent.
        candidates = [declared[key] for key in (raw, reg_name) if key in declared]
        action = max(candidates, key=_STRENGTH.get, default=default_action)
        if action is None:
            # Refused by default: nobody has read this tool enough to name what it can do, and a tool
            # nobody classified matches no grant. Not registering it says the same thing louder, and
            # before a request rather than during one.
            unclassified.append(reg_name)
            continue
        plugin = MCPToolPlugin(tdesc, client, name=reg_name, default_side_effecting=default_side_effecting,
                               action=action)
        registry.register(plugin)
        registered.append(reg_name)
    if unclassified:
        warnings.warn(
            f"mount_mcp refused to mount {len(unclassified)} tool(s) with no risk class: {sorted(unclassified)}. "
            f"Pass actions={{...}} for each one, or default_action='write' to say in one place that this whole "
            f"server is assumed consequential. An MCP server is code this repository did not write and cannot "
            f"read, so the class is no longer something it hands out by default.", stacklevel=2)
    return registered
