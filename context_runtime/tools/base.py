"""Tool contracts, registry and approval gate.

These definitions live in ``agent_harness.tools`` (github.com/redevops-io/agent-harness) and are re-exported here
unchanged so existing imports keep working. They used to be a copy; the copy had no tests tying it to the original
and could drift. ``agent-harness`` is standard-library only, so depending on it adds no transitive dependencies.

Two of these names are load-bearing outside this repository. ``set_default_authorizer`` is the install point an
enterprise permissions plane uses once at start-up (``agentic_os.app_gate.install_gate`` reaches the engine through
this module), and the risk-class vocabulary (``ACTIONS``, ``ToolSpec.action``) is what a registration declares its
risk in. Where Context Runtime decides *who* authorizes one of its registries, as opposed to which engine answers,
is :mod:`context_runtime.tools.authz`.
"""
from __future__ import annotations

try:
    import agent_harness.tools  # noqa: F401
except ModuleNotFoundError as exc:                           # the `agents` extra is not installed
    if exc.name != "agent_harness" and not (exc.name or "").startswith("agent_harness."):
        raise
    # Still a ModuleNotFoundError named agent_harness, so a caller that guards this import with `except ImportError` (or reads
    # `exc.name`) behaves as before; only the message says what to install. contract facts (context_runtime.contracts) and the
    # source verifier never import this module.
    raise ModuleNotFoundError(
        "context_runtime.tools needs agent-harness, which is not installed: it is the optional `agents` extra "
        "(pip install 'context-runtime[agents]'). Contract facts (context_runtime.contracts) do not need it.",
        name="agent_harness") from exc

from agent_harness.tools import (  # noqa: F401, E402  (re-exports)
    ACTIONS,
    ApprovalPolicy,
    Approver,
    Authorization,
    Authorizer,
    Decision,
    PolicyReason,
    RegistryConfigurationError,
    ToolClassificationError,
    ToolError,
    ToolPlugin,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    ValidationReport,
    current_principal,
    default_authorizer_installed,
    function_tool,
    local_trusted_authorizer,
    set_default_authorizer,
)

__all__ = [
    "ACTIONS", "ApprovalPolicy", "Approver", "Authorization", "Authorizer", "Decision", "PolicyReason",
    "RegistryConfigurationError", "ToolClassificationError", "ToolError", "ToolPlugin", "ToolRegistry",
    "ToolResult", "ToolSpec", "ValidationReport", "current_principal", "default_authorizer_installed",
    "function_tool", "local_trusted_authorizer", "set_default_authorizer",
]
