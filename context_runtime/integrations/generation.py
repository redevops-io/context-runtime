"""Generation strategy for the chat answer (standard mode): which existing answer strategy writes the reply, and the
system message it is written under.

Every strategy is composed on the same base: the fixed grounded prompt the chat shim has always used, a citation and
grounding rule that is identical for every strategy, and the same scoped RETRIEVED CONTEXT. A strategy adds only an
answer-style paragraph (the existing ``reasoner.strategies`` arms: terse, reason, decompose, mapreduce), so no strategy
can widen the evidence, drop the citation requirement or relax grounding. The fixed grounded prompt on its own is the
baseline and the deterministic fallback.

Selection is non-learning: the planner's ladder entry point for the request's intent bucket (the static, per-bucket
prior in ``reasoner.strategies``), with no extra model call to choose. Nothing here reads or writes learned state.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

FIXED = "fixed_grounded"
GENERATION_POLICIES = ("adaptive", "fixed")

# The chat shim's grounded-answer prompt, unchanged: the baseline and the fallback.
FIXED_PREAMBLE = ("You are a helpful assistant. Answer using the RETRIEVED CONTEXT below when "
                  "relevant, citing [n]. If it is insufficient, say so.")
# Added to every non-baseline strategy, verbatim: the answer-style paragraph may change how the answer is written,
# never what it may rest on or how it is cited.
GROUNDING_RULE = ("Grounding and citations (these rules apply whatever the answer style below says): use only facts "
                  "stated in the RETRIEVED CONTEXT; cite every fact with its [n]; never cite a source that is not in "
                  "the RETRIEVED CONTEXT; if the context does not contain the answer, say so instead of guessing.")
# The answer style is the runtime's; the output format belongs to the client. A style that asks for an 'Answer:' line
# must not override a client's own format (for example a required final-answer line).
FORMAT_RULE = ("Output format: if other instructions in this conversation prescribe the reply's format (for example a "
               "final-answer line), follow them exactly; they take precedence over the answer style's format.")
CONTEXT_CHARS = 6000


def policy_from_env() -> str:
    v = os.getenv("CR_ADAPTIVE_GENERATION", "adaptive").strip().lower()
    if v in ("off", "fixed", "0", "false", "no"):
        return "fixed"
    if v in ("adaptive", "on", "auto", "1", "true", "yes", ""):
        return "adaptive"
    raise ValueError(f"CR_ADAPTIVE_GENERATION={v!r}: expected adaptive or fixed")


@dataclass(frozen=True)
class GenerationChoice:
    selected: str            # the strategy the selection picked (FIXED when it picked the baseline)
    source: str              # why
    fallback: dict | None    # {"from", "to", "reason"} when the selection could not decide


def choose(bucket: str, ladder: list[str] | tuple[str, ...], policy: str) -> GenerationChoice:
    """The strategy to write the answer with. ``ladder`` is the planner's generation ladder for the intent bucket,
    entry point first. Deterministic; no model call."""
    from ..reasoner import strategies as genstrat
    if policy == "fixed":
        return GenerationChoice(FIXED, "pinned to the fixed grounded prompt (CR_ADAPTIVE_GENERATION=fixed)", None)
    if not genstrat.enabled():
        return GenerationChoice(FIXED, "generation-strategy layer off",
                                {"from": None, "to": FIXED, "reason": "no strategy ladder (CR_GENSTRATEGY off)"})
    entry = ladder[0] if ladder else None
    if not entry:
        return GenerationChoice(FIXED, "no ladder for the intent",
                                {"from": None, "to": FIXED, "reason": f"no strategy ladder for bucket {bucket!r}"})
    if entry == "single_shot":
        return GenerationChoice(FIXED, "the ladder entry point is the legacy single-shot answer", None)
    if entry not in genstrat.STRATEGIES:
        return GenerationChoice(FIXED, "unknown strategy",
                                {"from": entry, "to": FIXED, "reason": f"strategy {entry!r} is not defined"})
    return GenerationChoice(entry, "the planner's ladder entry point for the intent bucket (static prior; generation "
                                   "arms price equally under the static cost model, so the entry point is kept)", None)


def compose_system(context: str, strategy: str) -> str:
    """The system message the answer is generated under. Baseline: exactly the fixed grounded prompt with the context.
    Any other strategy: the same prompt, the same grounding rule, its answer style, the same context."""
    block = f"RETRIEVED CONTEXT:\n{(context or '')[:CONTEXT_CHARS]}"
    if strategy == FIXED:
        return f"{FIXED_PREAMBLE}\n\n{block}"
    from ..reasoner import strategies as genstrat
    if strategy not in genstrat.STRATEGIES:
        raise KeyError(strategy)
    style = genstrat.STRATEGIES[strategy].system
    return f"{FIXED_PREAMBLE}\n\n{GROUNDING_RULE}\n\nANSWER STYLE ({strategy}): {style}\n\n{FORMAT_RULE}\n\n{block}"


def usage_cost(usage: dict | None) -> float | None:
    """Inference cost of one call from its reported usage, when per-token prices are configured
    (CR_PRICE_PROMPT_PER_MTOK / CR_PRICE_COMPLETION_PER_MTOK, USD per million tokens); else None."""
    pp, pc = os.getenv("CR_PRICE_PROMPT_PER_MTOK"), os.getenv("CR_PRICE_COMPLETION_PER_MTOK")
    if not usage or pp is None or pc is None:
        return None
    try:
        return round((int(usage.get("prompt_tokens") or 0) * float(pp)
                      + int(usage.get("completion_tokens") or 0) * float(pc)) / 1e6, 8)
    except (TypeError, ValueError):
        return None


def add_usage(total: dict, usage: dict | None) -> dict:
    """Fold one generation call into the running totals. ``usage_complete`` stays true only while every call reported
    its prompt and completion tokens."""
    reported = bool(usage) and usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None
    total["usage_complete"] = bool(total.get("usage_complete", True)) and reported
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[k] = int(total.get(k) or 0) + int((usage or {}).get(k) or 0)
    c = usage_cost(usage)
    if c is not None:
        total["cost_usd"] = round(float(total.get("cost_usd") or 0.0) + c, 8)
    total.setdefault("cost_usd", None)
    total["calls"] = int(total.get("calls") or 0) + 1
    return total
